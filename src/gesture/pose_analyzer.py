# MediaPipe Pose-based Namaste gesture detection.
# Uses weighted multi-factor confidence scoring.

import cv2
import numpy as np
import mediapipe as mp
import os
import urllib.request


class PoseAnalyzer:
    """Detects Namaste gestures using MediaPipe Pose Landmarker + geometric rules."""

    # Key landmark indices
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

    POSE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/"
        "pose_landmarker_full.task"
    )

    def __init__(self, pose_config, thresholds, weights, norm):
        self.config = pose_config
        self.thresholds = thresholds
        self.weights = weights
        self.norm = norm

        # Download model if missing
        model_path = "models/pose_landmarker.task"
        if not os.path.exists(model_path):
            self._download_model(model_path)

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.config.min_detection_confidence,
            min_pose_presence_confidence=self.config.min_tracking_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self.pose = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def _download_model(self, model_path):
        """Download MediaPipe Pose Landmarker model."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        try:
            print(f"[INIT] Downloading pose landmarker model -> {model_path}")
            with urllib.request.urlopen(self.POSE_MODEL_URL, timeout=60) as resp:
                with open(model_path, "wb") as out:
                    out.write(resp.read())
            if os.path.getsize(model_path) < 1024 * 1024:
                raise RuntimeError("Downloaded file too small, might be corrupt.")
        except Exception as e:
            raise RuntimeError(
                f"Cannot download pose model to {model_path}. Error: {e}"
            ) from e

    def _get_landmarks(self, crop):
        """Run pose detection on a person crop."""
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.pose.detect(mp_image)

        return result.pose_landmarks[0] if result.pose_landmarks else None

    def _is_namaste(self, landmarks):
        """Check if pose landmarks form a Namaste gesture."""
        if not landmarks:
            return False, 0.0

        try:
            lw = landmarks[self.LEFT_WRIST]
            rw = landmarks[self.RIGHT_WRIST]
            le = landmarks[self.LEFT_ELBOW]
            re = landmarks[self.RIGHT_ELBOW]
            ls = landmarks[self.LEFT_SHOULDER]
            rs = landmarks[self.RIGHT_SHOULDER]
            nose = landmarks[self.NOSE]
            lh = landmarks[self.LEFT_HIP]
            rh = landmarks[self.RIGHT_HIP]
        except IndexError:
            return False, 0.0

        t = self.thresholds

        # Check shoulder visibility
        if ls.visibility < t.shoulder_visibility_min or rs.visibility < t.shoulder_visibility_min:
            return False, 0.0

        # Calculate distances (normalized by shoulder width)
        shoulder_width = np.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2)
        if shoulder_width < 1e-6:
            return False, 0.0

        # Upright posture check — reject bent-over poses
        shoulder_mid_y = (ls.y + rs.y) / 2
        hip_mid_y = (lh.y + rh.y) / 2
        torso_height = abs(hip_mid_y - shoulder_mid_y)
        if torso_height < shoulder_width * 0.5:
            # Person is bent over (torso too short relative to shoulder width)
            return False, 0.0

        hand_distance = np.sqrt((lw.x - rw.x) ** 2 + (lw.y - rw.y) ** 2)
        elbow_distance = np.sqrt((le.x - re.x) ** 2 + (le.y - re.y) ** 2)

        norm_hand_distance = hand_distance / shoulder_width
        norm_elbow_distance = elbow_distance / shoulder_width

        # Positional checks
        shoulder_y = (ls.y + rs.y) / 2
        hand_y = (lw.y + rw.y) / 2
        hand_x = (lw.x + rw.x) / 2
        shoulder_x = (ls.x + rs.x) / 2

        center_offset = abs(hand_x - shoulder_x)
        below_nose = hand_y > nose.y + t.nose_offset_min
        chest_level_error = abs(hand_y - shoulder_y)

        # Boolean checks
        hands_together = norm_hand_distance < t.hand_distance_max
        elbows_together = norm_elbow_distance < t.elbow_distance_max

        # FILTER 1: Mid-torso height — hands must be above midpoint of torso
        # (rejects waist-level phone-holding, money-counting)
        mid_torso_y = (shoulder_y + hip_mid_y) / 2
        hands_above_midtorso = hand_y < mid_torso_y

        # FILTER 2: Elbow flare — elbows must be spread out, not tucked in
        # (Namaste = elbows push outward; phone = elbows tucked to ribs)
        elbow_width = abs(le.x - re.x)
        elbows_flared = elbow_width > shoulder_width * 0.6

        # FILTER 3: Wrists raised — at or above elbow level
        # In MediaPipe y: 0=top, 1=bottom, so wrist.y < elbow.y means higher
        wrists_raised = (lw.y < le.y + 0.03) and (rw.y < re.y + 0.03)

        is_namaste = (
            hands_together
            and chest_level_error < t.chest_level_max
            and center_offset < t.center_offset_max
            and below_nose
            and hands_above_midtorso
            and elbows_flared
            and wrists_raised
        )

        # Compute confidence score
        confidence = self._compute_confidence(
            norm_hand_distance=norm_hand_distance,
            chest_level_error=chest_level_error,
            center_offset=center_offset,
            norm_elbow_distance=norm_elbow_distance,
            left_wrist_vis=lw.visibility,
            right_wrist_vis=rw.visibility,
            wrists_raised=wrists_raised,
            hands_together=hands_together,
            chest_level_good=chest_level_error < t.chest_level_max * 0.7,
            below_nose=below_nose,
        )

        return is_namaste, round(float(confidence), 3)

    def _compute_confidence(self, **kw):
        """Compute weighted multi-factor Namaste confidence (0.0 to 1.0)."""
        w = self.weights
        n = self.norm

        closeness = max(0.0, 1.0 - min(kw["norm_hand_distance"] / n.hand_distance_divisor, 1.0))
        chest_level = max(0.0, 1.0 - min(kw["chest_level_error"] / n.chest_level_divisor, 1.0))
        center = max(0.0, 1.0 - min(kw["center_offset"] / n.center_offset_divisor, 1.0))
        elbow = max(0.0, 1.0 - min(kw["norm_elbow_distance"] / n.elbow_distance_divisor, 1.0))
        wrist_vis = min((kw["left_wrist_vis"] + kw["right_wrist_vis"]) / 2.0, 1.0)

        confidence = (
            w.closeness * closeness
            + w.chest_level * chest_level
            + w.center_alignment * center
            + w.elbow_alignment * elbow
            + w.wrist_visibility * wrist_vis
        )

        if kw["wrists_raised"]:
            confidence += w.folded_arms_bonus
        if kw["hands_together"] and kw["chest_level_good"] and kw["below_nose"]:
            confidence += w.strong_match_bonus
        if not kw["below_nose"]:
            confidence *= w.above_nose_penalty

        return float(np.clip(confidence, 0.0, 1.0))

    def detect(self, crop):
        """Run Namaste detection on a single person crop.

        Returns:
            (gesture_label, confidence) — ("Namaste", 0.87) or ("None", 0.0)
        """
        if crop is None or crop.size == 0:
            return "None", 0.0

        landmarks = self._get_landmarks(crop)
        is_namaste, confidence = self._is_namaste(landmarks)

        if is_namaste and confidence >= 0.55: 
            return "Namaste", confidence
        return "None", 0.0

    def detect_batch(self, staff_detections):
        """Run Namaste detection on all staff crops.

        Returns:
            List of staff dicts that performed Namaste (with gesture + gesture_confidence added).
        """
        namaste_detections = []

        for det in staff_detections:
            gesture, confidence = self.detect(det["crop"])

            if gesture != "Namaste":
                continue

            det["gesture"] = gesture
            det["gesture_confidence"] = confidence
            namaste_detections.append(det)

        return namaste_detections

    def close(self):
        """Release MediaPipe resources."""
        if self.pose is not None:
            self.pose.close()
