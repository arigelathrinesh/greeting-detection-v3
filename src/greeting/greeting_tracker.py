# Greeting tracker with temporal smoothing and cooldown debouncing.

import time
from collections import deque
from dataclasses import dataclass


@dataclass
class GreetingEvent:
    """Confirmed greeting event."""
    timestamp: str
    track_id: int
    brand: str
    peak_confidence: float


class GreetingTracker:
    """Tracks greeting state per person using a sliding window + cooldown."""

    def __init__(self, tracker_config, source_fps=25):
        self.window_size = tracker_config.smoothing_window
        self.confirmation_ratio = tracker_config.confirmation_ratio
        self.cooldown_seconds = tracker_config.cooldown_seconds
        self.fps = source_fps
        self.max_namaste_frames = int(source_fps * 2.5)  # ~2.5 sec max

        # Per-track state: {track_id: deque of booleans}
        self._windows = {}
        # Per-track confidence history: {track_id: deque of floats}
        self._confidences = {}
        # Cooldown timestamps: {track_id: last_greeting_time}
        self._cooldowns = {}
        # Consecutive Namaste frame counter: {track_id: int}
        self._consecutive = {}

    def update(self, staff_detections, namaste_detections, frame_count):
        """Update greeting state and return confirmed events.

        Args:
            staff_detections: All detected staff this frame.
            namaste_detections: Staff performing Namaste this frame.
            frame_count: Current frame number.

        Returns:
            List of GreetingEvent for newly confirmed greetings.
        """
        namaste_ids = {d["track_id"] for d in namaste_detections}
        namaste_conf = {d["track_id"]: d.get("gesture_confidence", 0.0) for d in namaste_detections}
        events = []

        for det in staff_detections:
            track_id = det["track_id"]
            is_namaste = track_id in namaste_ids
            confidence = namaste_conf.get(track_id, 0.0)

            # Initialize window if new track
            if track_id not in self._windows:
                self._windows[track_id] = deque(maxlen=self.window_size)
                self._confidences[track_id] = deque(maxlen=self.window_size)
                self._consecutive[track_id] = 0

            # FILTER 3: Max duration — if held too long, it's phone/tool, not greeting
            if is_namaste:
                self._consecutive[track_id] += 1
            else:
                self._consecutive[track_id] = 0

            if self._consecutive[track_id] > self.max_namaste_frames:
                # Held too long — suppress as static pose (phone, tool, etc.)
                is_namaste = False

            # Push current frame's result
            self._windows[track_id].append(is_namaste)
            self._confidences[track_id].append(confidence)

            # Check if window meets confirmation ratio
            window = self._windows[track_id]
            if len(window) < 2:   # Need at least 2 frames
                continue

            namaste_ratio = sum(window) / len(window)

            if namaste_ratio >= self.confirmation_ratio:
                # Check cooldown
                now = time.time()
                last_greeting = self._cooldowns.get(track_id, 0)

                if now - last_greeting < self.cooldown_seconds:
                    continue    # Still in cooldown

                # Confirmed greeting!
                self._cooldowns[track_id] = now
                peak_conf = max(self._confidences[track_id])

                event = GreetingEvent(
                    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                    track_id=track_id,
                    brand=det.get("brand", "UNKNOWN"),
                    peak_confidence=round(peak_conf, 3),
                )
                events.append(event)

                # Reset window after confirmation
                self._windows[track_id].clear()
                self._confidences[track_id].clear()
                self._consecutive[track_id] = 0

        return events

    def cleanup(self, active_track_ids):
        """Remove state for tracks that are no longer active."""
        for track_id in list(self._windows.keys()):
            if track_id not in active_track_ids:
                del self._windows[track_id]
                self._confidences.pop(track_id, None)
                self._cooldowns.pop(track_id, None)
                self._consecutive.pop(track_id, None)
