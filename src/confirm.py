"""Temporal confirmation.

A class is accepted only when it is seen in at least `confirm_frames` of the
last `buffer_frames` frames. This helps filter isolated animal detections.
"""
from __future__ import annotations

from collections import deque

from .classes import CLASSES


def detection_threshold(detection, default, specialist_thresholds=None):
    """Use a label-specific floor only for detections from the night specialist."""
    if detection.get("pass") == "night_specialist":
        return (specialist_thresholds or {}).get(detection.get("raw_label"), default)
    return default


class TemporalConfirmer:
    def __init__(self, confirm_frames=3, buffer_frames=5, accept_confidence=0.6,
                 specialist_confidence_by_label=None, specialist_confirm_frames_by_label=None):
        self.k = confirm_frames
        self.buffer = deque(maxlen=buffer_frames)
        self.tc = accept_confidence
        self.specialist_tc = specialist_confidence_by_label or {}
        self.specialist_k = specialist_confirm_frames_by_label or {}
        self.specialist_buffer = deque(maxlen=buffer_frames)

    def update(self, detections):
        """Add one frame of detections and return the set of confirmed classes."""
        present = {
            d["cls"] for d in detections
            if d["confidence"] >= detection_threshold(d, self.tc, self.specialist_tc)
        }
        specialist_present = {
            (d["cls"], d["raw_label"]) for d in detections
            if d.get("pass") == "night_specialist"
            and d["confidence"] >= detection_threshold(d, self.tc, self.specialist_tc)
        }
        self.buffer.append(present)
        self.specialist_buffer.append(specialist_present)
        confirmed = set()
        for c in CLASSES:
            specialist_votes = {}
            for entries in self.specialist_buffer:
                for cls, label in entries:
                    if cls == c and label in self.specialist_k:
                        specialist_votes[label] = specialist_votes.get(label, 0) + 1
            specialist_ok = any(votes >= self.specialist_k[label]
                                for label, votes in specialist_votes.items())
            if specialist_ok or sum(1 for frame in self.buffer if c in frame) >= self.k:
                confirmed.add(c)
        return confirmed

    def counts(self):
        return {c: sum(1 for f in self.buffer if c in f) for c in CLASSES}

    def reset(self):
        self.buffer.clear()
        self.specialist_buffer.clear()
