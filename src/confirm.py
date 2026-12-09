"""Temporal confirmation.

A class is accepted only when it is seen in at least `confirm_frames` of the
last `buffer_frames` frames. This helps filter isolated animal detections.
"""
from __future__ import annotations

from collections import deque

from .classes import CLASSES


class TemporalConfirmer:
    def __init__(self, confirm_frames=3, buffer_frames=5, accept_confidence=0.6):
        self.k = confirm_frames
        self.buffer = deque(maxlen=buffer_frames)
        self.tc = accept_confidence

    def update(self, detections):
        """Add one frame of detections and return the set of confirmed classes."""
        present = {d["cls"] for d in detections if d["confidence"] >= self.tc}
        self.buffer.append(present)
        confirmed = set()
        for c in CLASSES:
            if sum(1 for frame in self.buffer if c in frame) >= self.k:
                confirmed.add(c)
        return confirmed

    def counts(self):
        return {c: sum(1 for f in self.buffer if c in f) for c in CLASSES}

    def reset(self):
        self.buffer.clear()
