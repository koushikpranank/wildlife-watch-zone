"""Optional CPU ByteTrack association for existing detection arrays."""

from collections import defaultdict
from math import ceil

import numpy as np


class ByteTrackAssociation:
    def __init__(self, settings, confidence, sample_fps):
        try:
            import supervision as sv
        except ImportError as exc:
            raise ValueError("ByteTrack requires the optional supervision==0.25.1 package. "
                             "Install it with python -m pip install supervision==0.25.1.") from exc
        if not hasattr(sv, "ByteTrack"):
            raise ValueError("Install supervision==0.25.1 to use the ByteTrack ablation.")
        self.backend = sv
        self.options = {
            "track_activation_threshold": settings.get("bytetrack_activation_confidence", confidence),
            "minimum_matching_threshold": settings.get("bytetrack_match_threshold", 0.8),
            "lost_track_buffer": ceil(30 * max(1.25, 2.5 / sample_fps)),
            "frame_rate": sample_fps,
        }
        self.reset()

    def reset(self):
        self.groups = {}

    def assign(self, candidates):
        groups = defaultdict(list)
        for index, item in candidates.items():
            groups[item["cls"]].append((index, item))
        assigned = {}
        for group in dict.fromkeys((*self.groups, *groups)):
            if group not in self.groups:
                self.groups[group] = self.backend.ByteTrack(**self.options)
            rows = groups[group]
            detections = self.backend.Detections(
                xyxy=np.asarray([item["box"] for _, item in rows], dtype=np.float32).reshape(-1, 4),
                confidence=np.asarray([item["confidence"] for _, item in rows], dtype=np.float32),
                data={"detection_index": np.asarray([index for index, _ in rows], dtype=int)},
            )
            tracked = self.groups[group].update_with_detections(detections)
            if tracked.tracker_id is None or not len(tracked.tracker_id):
                continue
            for index, identity in zip(tracked.data["detection_index"], tracked.tracker_id, strict=True):
                if identity >= 0:
                    assigned[int(index)] = (group, int(identity))
        return assigned
