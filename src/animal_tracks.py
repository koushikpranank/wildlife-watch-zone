"""Short-lived tracks used to confirm positions and exits on observed frames."""

from dataclasses import dataclass
from math import hypot

import cv2

from .classes import HUMAN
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
    near_inside: tuple[float, float] | None = None
    early_inside_samples: int = 0
    early_outside_samples: int = 0
    early_distance: float | None = None


class AnimalTracker:
    def __init__(self, boundary, *, groups, confidence, margin=0.015, confirmations=2, timeout=1.25,
                 arming="strict", early_confidence=0.70, approach_margin=0.15, person_anchor="center"):
        self.boundary = boundary
        self.groups = frozenset(groups)
        self.confidence = confidence
        self.margin = margin
        self.confirmations = confirmations
        self.timeout = timeout
        self.arming = arming
        self.early_confidence = max(confidence, early_confidence)
        self.approach_margin = approach_margin
        self.person_anchor = person_anchor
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

    def _early_exit(self, track, detection, now, distance, tolerance, shortest_side):
        if detection["confidence"] < self.early_confidence:
            track.early_inside_samples = 0
            track.early_outside_samples = 0
            track.early_distance = None
            return False
        if distance >= 0:
            near = 0 < distance <= self.approach_margin * shortest_side
            track.near_inside = (now, distance) if near else None
            track.early_inside_samples = track.early_inside_samples + 1 if near else 0
            track.early_outside_samples = 0
            track.early_distance = None
            return False
        if track.near_inside is None or now - track.near_inside[0] > self.timeout:
            return False
        # Two credible inside positions can support one decisive outside position.
        # Keep a stronger distance and overlap check for this fast transition.
        decisive = (track.early_inside_samples >= self.confirmations
                    and track.near_inside[1] <= max(tolerance, 0.01 * shortest_side)
                    and distance < -max(3 * tolerance, 0.035 * shortest_side)
                    and now - track.seen <= min(self.timeout, 0.75)
                    and overlap(track.detection["box"], detection["box"]) >= 0.5)
        track.early_inside_samples = 0
        previous = track.early_distance
        # The signed distance must move away from the boundary on the outside.
        track.early_outside_samples = track.early_outside_samples + 1 if previous is None or distance < previous else 1
        track.early_distance = distance
        return decisive or (track.early_outside_samples >= self.confirmations and distance < -tolerance
                            and track.near_inside[1] - distance > max(2 * tolerance, 0.02 * shortest_side))

    def _observe(self, track, detection, now, contour, shortest_side, anchor):
        x, y = _anchor(detection["box"])
        if now > track.seen:
            ox, oy = _anchor(track.detection["box"])
            elapsed = now - track.seen
            track.vx = 0.35 * track.vx + 0.65 * (x - ox) / elapsed
            track.vy = 0.35 * track.vy + 0.65 * (y - oy) / elapsed
        box = detection["box"]
        position_y = (box[1] + box[3]) / 2 if anchor == "center" else y
        distance = cv2.pointPolygonTest(contour, (x, position_y), True)
        tolerance = self.margin * shortest_side
        eligible = detection["confidence"] >= self.confidence
        track.inside_samples = track.inside_samples + 1 if eligible and distance > tolerance else 0
        track.outside_samples = track.outside_samples + 1 if eligible and distance < -tolerance else 0
        entered = not track.armed and track.inside_samples >= self.confirmations
        if entered:
            track.armed = True
        exited = track.armed and track.outside_samples >= self.confirmations
        if self.arming == "adaptive":
            exited = self._early_exit(track, detection, now, distance, tolerance, shortest_side) or exited
        track.detection, track.seen = detection, now
        if exited:
            track.armed = False
            track.near_inside = track.early_distance = None
            track.early_outside_samples = 0
            track.early_inside_samples = 0
        position = "inside" if distance > tolerance else "outside" if distance < -tolerance else "edge"
        return position, entered, exited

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
            track.early_inside_samples = 0
            track.early_outside_samples = 0
            track.early_distance = None

        mapped, exits = list(detections), []
        for index, detection in candidates.items():
            track = assigned.get(index)
            if track is None:
                if detection["confidence"] < self.confidence:
                    continue
                track = Track(self.next_id, detection, now)
                self.tracks[track.id] = track
                self.next_id += 1
            anchor = self.person_anchor if detection["cls"] == HUMAN else "feet"
            position, entered, exited = self._observe(track, detection, now, self.contour, shortest_side, anchor)
            mapped[index] = {**detection, "track_id": track.id, "boundary_position": position,
                             "boundary_anchor": anchor, "boundary_entered": entered}
            if exited:
                exits.append(mapped[index])
        return mapped, exits
