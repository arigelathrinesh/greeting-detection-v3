# Visual annotation overlay for the live video feed.

import cv2

# Brand-specific colors (BGR)
BRAND_COLORS = {
    "BPCL": (0, 200, 255),     # Orange-yellow
    "HPCL": (255, 150, 0),     # Blue
    "IOCL": (0, 140, 255),     # Red-orange
}
GREETING_COLOR = (0, 220, 0)   # Green — for active greeting
DEFAULT_COLOR = (200, 200, 200)


class Visualizer:
    """Draws bounding boxes, brand labels, and greeting indicators on frames."""

    def draw_detections(self, frame, staff_detections, greeting_track_ids=None):
        """Draw bounding boxes and brand labels for all detected staff.

        Args:
            frame: BGR numpy array.
            staff_detections: List of detection dicts.
            greeting_track_ids: Set of track_ids currently performing Namaste.
        """
        if greeting_track_ids is None:
            greeting_track_ids = set()

        for det in staff_detections:
            x1, y1, x2, y2 = det["bbox"]
            brand = det.get("brand", "UNKNOWN")
            confidence = det.get("confidence", 0.0)
            track_id = det.get("track_id", -1)
            is_greeting = track_id in greeting_track_ids

            # Green box if greeting, brand color otherwise
            if is_greeting:
                color = GREETING_COLOR
                label = f"#{track_id} {brand} GREETING"
                thickness = 3
            else:
                color = BRAND_COLORS.get(brand, DEFAULT_COLOR)
                label = f"#{track_id} {brand} {confidence:.2f}"
                thickness = 2

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # Label background
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    def draw_info(self, frame, fps, frame_count):
        """Draw FPS and frame count overlay."""
        h = frame.shape[0]
        info = f"FPS: {fps:.1f} | Frame: {frame_count}"
        cv2.putText(frame, info, (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
