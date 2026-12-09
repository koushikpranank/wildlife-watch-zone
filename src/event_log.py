"""Write one CSV row per analyzed image or sampled video frame."""

import csv
import datetime as dt
from pathlib import Path
from threading import Lock
from uuid import uuid4

FIELDS = [
    "timestamp", "run_id", "source", "frame", "video_time_s", "watch_zone",
    "zone_classes", "confidence", "status", "wildlife_event", "reason",
]
_WRITE_LOCK = Lock()


class EventLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid4().hex

    def add(self, source, frame_index, video_time, zone, classes, confidence,
            status, event_number, reason):
        row = {
            "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "source": source,
            "frame": frame_index,
            "video_time_s": round(float(video_time), 2),
            "watch_zone": zone.as_row(),
            "zone_classes": "|".join(sorted(classes)) or "none",
            "confidence": round(float(confidence), 3),
            "status": status,
            "wildlife_event": event_number,
            "reason": reason,
        }
        with _WRITE_LOCK, self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        return row
