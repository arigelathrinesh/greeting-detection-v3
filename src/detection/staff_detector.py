# Custom YOLO staff detection with ByteTrack tracking.
# Single-stage: detects staff AND classifies brand in one pass.

from ultralytics import YOLO

class StaffDetector:
    """Detects and tracks petrol bunk staff using a custom YOLOv8 model.
    
    Combines detection + classification + tracking in a single model call.
    Only detects staff classes (no generic 'person' class).
    """

    def __init__(self, detection_config, filter_config):
        self.model = YOLO(detection_config.model_path)
        self.confidence = detection_config.confidence
        self.brand_map = detection_config.brand_map
        self.class_names = detection_config.staff_classes
        self.iou_threshold = 0.45  # Aggressive NMS to prevent double boxes

        # Person filter thresholds
        self.min_area_ratio = filter_config.min_area_ratio
        self.min_aspect_ratio = filter_config.min_aspect_ratio
        self.min_crop_height = filter_config.min_crop_height

    def detect(self, frame):
        """Run detection + tracking on one frame.

        Args:
            frame: BGR numpy array from VideoProcessor.

        Returns:
            List of dicts, each containing:
                track_id   (int)   — ByteTrack assigned ID
                bbox       (tuple) — (x1, y1, x2, y2) pixel coordinates
                confidence (float) — detection confidence
                brand      (str)   — mapped brand name (BPCL, HPCL, IOCL)
                class_name (str)   — raw class name from YOLO
                crop       (ndarray) — cropped staff image from frame
        """
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w

        # Run YOLO detection + ByteTrack tracking
        results = self.model.track(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            persist=True,
            verbose=False,
        )

        detections = []
        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return detections

        # If tracker hasn't assigned IDs yet, skip this frame
        if boxes.id is None:
            return detections

        for box, track_id, conf, cls_id in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.id.cpu().numpy().astype(int),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy().astype(int),
        ):
            x1, y1, x2, y2 = box.astype(int)

            # Clamp to frame boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_w, x2)
            y2 = min(frame_h, y2)

            w = x2 - x1
            h = y2 - y1

            # Reject zero/negative-area crops
            if w <= 0 or h <= 0:
                continue

            # Apply person filter
            if not self._passes_filter(w, h, frame_area):
                continue

            # Get class name and map to brand
            class_name = self.model.names.get(cls_id, f"class_{cls_id}")
            brand = self.brand_map.get(class_name, class_name.upper())

            # Crop the staff member from the frame
            crop = frame[y1:y2, x1:x2]

            detections.append({
                "track_id": int(track_id),
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "confidence": float(conf),
                "brand": brand,
                "class_name": class_name,
                "crop": crop,
            })

        return self._suppress_contained_boxes(detections)

    def _passes_filter(self, w, h, frame_area):
        """Check if a bounding box passes all filter rules."""
        box_area = w * h
        return (
            box_area / frame_area >= self.min_area_ratio
            and h / w >= self.min_aspect_ratio
            and h >= self.min_crop_height
        )

    def _suppress_contained_boxes(self, detections):
        """Remove smaller boxes that are mostly contained inside a larger box.

        This fixes duplicate annotations where the same person has both
        a full-body box and a torso-only box from the training data.
        """
        if len(detections) <= 1:
            return detections

        keep = [True] * len(detections)

        for i in range(len(detections)):
            if not keep[i]:
                continue
            x1_i, y1_i, x2_i, y2_i = detections[i]["bbox"]
            area_i = (x2_i - x1_i) * (y2_i - y1_i)

            for j in range(len(detections)):
                if i == j or not keep[j]:
                    continue
                x1_j, y1_j, x2_j, y2_j = detections[j]["bbox"]
                area_j = (x2_j - x1_j) * (y2_j - y1_j)

                # Calculate intersection
                inter_x1 = max(x1_i, x1_j)
                inter_y1 = max(y1_i, y1_j)
                inter_x2 = min(x2_i, x2_j)
                inter_y2 = min(y2_i, y2_j)

                if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                    continue

                inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                smaller_area = min(area_i, area_j)

                # If >60% of the smaller box is inside the larger box
                containment = inter_area / smaller_area if smaller_area > 0 else 0

                if containment > 0.60:
                    # Remove the smaller box, keep the larger (full body)
                    if area_i < area_j:
                        keep[i] = False
                    else:
                        keep[j] = False

        return [d for d, k in zip(detections, keep) if k]

    def reset_tracker(self):
        """Reset ByteTrack state. Call when switching video sources."""
        self.model.predictor = None
