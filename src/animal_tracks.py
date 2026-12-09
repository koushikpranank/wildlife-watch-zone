"""Short-lived animal tracks used to confirm exits on observed frames."""

from dataclasses import dataclass
from math import hypot

import cv2

from .live_detector import overlap


def _anchor(box):
    return (box[0] + box[2]) / 2, float(box[3])


@dataclass
class Track:
    id: int
    detection: dict
    seen: float
    vx: float = 0.0
    vy: float = 0.0
    inside_samples: int = 0
    outside_samples: int = 0
    armed: bool = False


class AnimalTracker:
    def __init__(self, boundary, *, groups, confidence, margin=0.015, confirmations=2, timeout=1.25):
        self.boundary = boundary
        self.groups = frozenset(groups)
        self.confidence = confidence
        self.margin = margin
        self.confirmations = confirmations
        self.timeout = timeout
        self.next_id = 1
        self.reset()

    def reset(self):
        self.tracks = {}
        self.frame_size = None

    def _association(self, track, detection, now, shortest_side):
        if track.detection["cls"] != detection["cls"]:
            return None
        old, new = track.detection["box"], detection["box"]
        old_x, old_y = _anchor(old)
        new_x, new_y = _anchor(new)
        elapsed = now - track.seen
        step = min(elapsed, 0.55)
        offset_x, offset_y = track.vx * step, track.vy * step
        scale = max(0.018 * shortest_side, 0.7 * max(old[2] - old[0], new[2] - new[0]),
                    0.30 * max(old[3] - old[1], new[3] - new[1]))
        distance = hypot(new_x - old_x - offset_x, new_y - old_y - offset_y)
        current_iou = overlap(old, new)
        if distance > min(0.14 * shortest_side, 1.3 * scale) and current_iou < 0.12:
            return None
        if hypot(new_x - old_x, new_y - old_y) > max(scale, (0.055 + 0.12 * elapsed) * shortest_side):
            return None
        projected = (old[0] + offset_x, old[1] + offset_y, old[2] + offset_x, old[3] + offset_y)
        same_species = track.detection["raw_label"] == detection["raw_label"]
        return distance / scale + 0.8 * (1 - max(overlap(projected, new), current_iou)) + 0.22 * (not same_species)

    def _observe(self, track, detection, now, contour, tolerance):
        x, y = _anchor(detection["box"])
        if now > track.seen:
            ox, oy = _anchor(track.detection["box"])
            elapsed = now - track.seen
            track.vx = 0.35 * track.vx + 0.65 * (x - ox) / elapsed
            track.vy = 0.35 * track.vy + 0.65 * (y - oy) / elapsed
        track.detection, track.seen = detection, now
        distance = cv2.pointPolygonTest(contour, (x, y), True)
        eligible = detection["confidence"] >= self.confidence
        track.inside_samples = track.inside_samples + 1 if eligible and distance > tolerance else 0
        track.outside_samples = track.outside_samples + 1 if eligible and distance < -tolerance else 0
        if track.inside_samples >= self.confirmations:
            track.armed = True
        exited = track.armed and track.outside_samples >= self.confirmations
        if exited:
            track.armed = False
        position = "inside" if distance > tolerance else "outside" if distance < -tolerance else "edge"
        return position, exited

    def update(self, detections, frame_shape, now):
        height, width = frame_shape[:2]
        if self.frame_size != (width, height):
            self.reset()
            self.frame_size = width, height
            self.contour = self.boundary.contour(width, height)
        shortest_side = min(height, width)
        self.tracks = {key: track for key, track in self.tracks.items() if now - track.seen <= self.timeout}
        candidates = {index: det for index, det in enumerate(detections) if det["cls"] in self.groups}
        pairs = sorted((score, index, key) for index, detection in candidates.items()
                       for key, track in self.tracks.items()
                       if (score := self._association(track, detection, now, shortest_side)) is not None)
        assigned, used = {}, set()
        for _, index, key in pairs:
            if index not in assigned and key not in used:
                assigned[index] = self.tracks[key]
                used.add(key)
        for key in self.tracks.keys() - used:
            track = self.tracks[key]
            track.inside_samples = track.outside_samples = 0

        mapped, exits = list(detections), []
        for index, detection in candidates.items():
            track = assigned.get(index)
            if track is None:
                if detection["confidence"] < self.confidence:
                    continue
                track = Track(self.next_id, detection, now)
                self.tracks[track.id] = track
                self.next_id += 1
            position, exited = self._observe(track, detection, now, self.contour, self.margin * shortest_side)
            mapped[index] = {**detection, "track_id": track.id, "boundary_position": position}
            if exited:
                exits.append(mapped[index])
        return mapped, exits
