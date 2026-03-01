# JSONL event logger for greeting events.

import json
import os

class EventLogger:
    """Append-only JSONL logger for greeting events."""

    def __init__(self, logging_config):
        self.log_path = logging_config.log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._file = open(self.log_path, "a")

    def log(self, event):
        """Write a GreetingEvent as a JSON line."""
        record = {
            "timestamp": event.timestamp,
            "track_id": event.track_id,
            "brand": event.brand,
            "peak_confidence": event.peak_confidence,
        }
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self):
        """Close the log file."""
        if self._file and not self._file.closed:
            self._file.close()
