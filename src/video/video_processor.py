# Video ingestion module.
# Handles webcam, video files, and RTSP/HTTP streams with auto-reconnect.

import cv2
import time


class VideoProcessor:
    """OpenCV VideoCapture wrapper with resize, FPS tracking, and auto-reconnect."""

    def __init__(self, video_config):
        self.source = video_config.source
        self.process_width = video_config.process_width
        self.reconnect_delay = video_config.reconnect_delay_seconds
        self.buffer_size = video_config.buffer_size

        # Only reconnect for streams, not file sources
        self._is_file = not self.source.isdigit() and not self.source.startswith("rtsp") and not self.source.startswith("http")
        self.reconnect_on_failure = video_config.reconnect_on_failure and not self._is_file

        self.cap = None
        self.fps = 0
        self._open()

    def _open(self):
        """Open the video source."""
        # Convert numeric string to int for webcam index
        source = int(self.source) if self.source.isdigit() else self.source

        self.cap = cv2.VideoCapture(source)

        if self.buffer_size:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

        if not self.cap.isOpened():
            raise ConnectionError(f"Cannot open video source: {self.source}")

        # Read native FPS (fallback to 25 if unavailable)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0 or self.fps > 120:
            self.fps = 25

    def read(self):
        """Read and resize one frame.

        Returns:
            (success, frame) — resized BGR numpy array, or (False, None) on failure.
        """
        if self.cap is None or not self.cap.isOpened():
            return self._reconnect() if self.reconnect_on_failure else (False, None)

        success, frame = self.cap.read()

        if not success:
            return self._reconnect() if self.reconnect_on_failure else (False, None)

        # Resize to process_width keeping aspect ratio
        if self.process_width and frame.shape[1] != self.process_width:
            h, w = frame.shape[:2]
            scale = self.process_width / w
            new_h = int(h * scale)
            frame = cv2.resize(frame, (self.process_width, new_h))

        return True, frame

    def _reconnect(self):
        """Attempt to reconnect to the video source."""
        print(f"[VIDEO] Connection lost. Retrying in {self.reconnect_delay}s...")
        self.release()
        time.sleep(self.reconnect_delay)

        try:
            self._open()
            print("[VIDEO] Reconnected successfully.")
            return self.read()
        except ConnectionError:
            print("[VIDEO] Reconnection failed.")
            return False, None

    def release(self):
        """Release the video capture."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
