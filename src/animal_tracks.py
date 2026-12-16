"""Short-lived tracks used to confirm positions and exits on observed frames."""

from dataclasses import dataclass
from math import hypot

import cv2

from .classes import HUMAN, LIVESTOCK, WILD
from .confirm import detection_threshold
from .crossing_options import Observation, forecast_exit, short_exit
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
    armed_observation: tuple[float, float, float] | None = None
    near_inside: tuple[float, float, float] | None = None
    early_inside_samples: int = 0
    early_outside_samples: int = 0
    early_distance: float | None = None
    missed_observations: int = 0
    boundary_distance: float | None = None
    path: tuple[Observation | None, Observation | None] = (None, None)
    filtered_anchor: tuple[float, float] | None = None
    external_id: tuple[str, int] | None = None


def _minimum_cost_assignment(costs, row_count, real_columns):
    """Globally match rows to real columns, preferring more valid matches first."""
    if not row_count or not real_columns:
        return {}
    unmatched, invalid = 1_000_000.0, 1_000_000_000.0
    matrix = []
    for row in range(row_count):
        matrix.append([costs.get((row, column), invalid) for column in range(real_columns)]
                      + [unmatched] * row_count)

    # Rectangular Hungarian algorithm. Extra dummy columns let every detection
    # remain unmatched without assigning an impossible track pair.
    rows, columns = row_count, real_columns + row_count
    u, v = [0.0] * (rows + 1), [0.0] * (columns + 1)
    p, way = [0] * (columns + 1), [0] * (columns + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        min_value = [float("inf")] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, columns + 1):
                if used[j]:
                    continue
                current = matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if current < min_value[j]:
                    min_value[j], way[j] = current, j0
                if min_value[j] < delta:
                    delta, j1 = min_value[j], j
            for j in range(columns + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    min_value[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assigned = {}
    for j in range(1, real_columns + 1):
        if p[j] and costs.get((p[j] - 1, j - 1)) is not None:
            assigned[p[j] - 1] = j - 1
    return assigned


class AnimalTracker:
    def __init__(self, boundary, *, groups, confidence, margin=0.015, confirmations=2, timeout=1.25,
                 arming="strict", early_confidence=0.70, approach_margin=0.15, person_anchor="center",
                 specialist_confidence_by_label=None, association="motion",
                 short_exit_enabled=False, possible_exit_enabled=False, anchor_alpha=1.0, assigner=None):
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
        self.specialist_tc = specialist_confidence_by_label or {}
        self.association = association
        self.short_exit_enabled = short_exit_enabled
        self.possible_exit_enabled = possible_exit_enabled
        self.anchor_alpha = anchor_alpha
        self.assigner = assigner
        self.next_id = 1
        self.reset()

    @classmethod
    def from_settings(cls, boundary, settings, confidence, sample_fps, *, assigner=None):
        return cls(boundary, groups=settings.get("boundary_groups", [LIVESTOCK]),
                   confidence=confidence, margin=settings.get("boundary_margin", 0.015),
                   arming=settings.get("boundary_arming", "strict"),
                   early_confidence=settings.get("boundary_early_confidence", 0.70),
                   approach_margin=settings.get("boundary_approach_margin", 0.15),
                   person_anchor=settings.get("person_boundary_anchor", "center"),
                   specialist_confidence_by_label=settings.get("specialist_min_confidence_by_label", {}),
                   association=settings.get("track_association", "motion"),
                   short_exit_enabled=settings.get("boundary_short_exit", False),
                   possible_exit_enabled=settings.get("boundary_possible_exit", False),
                   anchor_alpha=settings.get("boundary_anchor_alpha", 1.0),
                   timeout=max(1.25, 2.5 / sample_fps), assigner=assigner)

    def reset(self):
        self.tracks = {}
        self.frame_size = None
        self.current_time = 0.0
        self.possible_exits = []
        if self.assigner is not None:
            self.assigner.reset()

    def _association(self, track, detection, now, shortest_side):
        if track.detection["cls"] != detection["cls"]:
            return None
        old, new = track.detection["box"], detection["box"]
        if self.association == "iou":
            similarity = overlap(old, new)
            return 1 - similarity if similarity >= 0.2 else None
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
            return None
        if distance >= 0:
            near = 0 < distance <= self.approach_margin * shortest_side
            track.near_inside = (now, distance, detection["confidence"]) if near else None
            track.early_inside_samples = track.early_inside_samples + 1 if near else 0
            track.early_outside_samples = 0
            track.early_distance = None
            return None
        if track.near_inside is None or now - track.near_inside[0] > self.timeout:
            return None
        # Two credible inside positions can support one decisive outside position.
        # Keep a stronger distance and overlap check for this fast transition.
        early_inside = track.early_inside_samples
        edge_limit = max(tolerance, 0.01 * shortest_side)
        outside_limit = max(3 * tolerance, 0.035 * shortest_side)
        gap = now - track.seen
        gap_limit = min(self.timeout, 0.75)
        iou = overlap(track.detection["box"], detection["box"])
        decisive = (early_inside >= self.confirmations and track.near_inside[1] <= edge_limit
                    and distance < -outside_limit and gap <= gap_limit and iou >= 0.5)
        track.early_inside_samples = 0
        previous = track.early_distance
        # The signed distance must move away from the boundary on the outside.
        track.early_outside_samples = track.early_outside_samples + 1 if previous is None or distance < previous else 1
        track.early_distance = distance
        crossing_depth = track.near_inside[1] - distance
        depth_limit = max(2 * tolerance, 0.02 * shortest_side)
        early = (track.early_outside_samples >= self.confirmations and distance < -tolerance
                 and crossing_depth > depth_limit)
        if not (decisive or early):
            return None
        trace = {"rule": "adaptive_decisive" if decisive else "adaptive_outward",
                 "score_threshold": self.early_confidence, "last_inside_distance_px": track.near_inside[1],
                 "last_inside_score": track.near_inside[2],
                 "seconds_since_inside": now - track.near_inside[0], "track_timeout_s": self.timeout}
        if decisive:
            trace.update(inside_samples=early_inside, outside_samples=1, last_box_iou=iou,
                         required_iou=0.5, gap_s=gap, maximum_gap_s=gap_limit,
                         inside_edge_limit_px=edge_limit, outside_depth_limit_px=outside_limit)
        else:
            trace.update(outside_samples=track.early_outside_samples, crossing_depth_px=crossing_depth,
                         minimum_crossing_depth_px=depth_limit,
                         near_edge_limit_px=self.approach_margin * shortest_side)
        return trace

    def _person_lower_edge(self, track, detection, now, contour, x, distance, tolerance, threshold):
        """Confirm a visible downward exit when the camera crops the bottom of a person."""
        _, height = self.frame_size
        _, top, _, bottom = detection["box"]
        _, old_top, _, old_bottom = track.detection["box"]
        minimum_score = max(0.50, threshold - 0.08)
        gap = now - track.seen
        if (not track.armed or track.missed_observations or not 0 < gap <= 0.75
                or detection["confidence"] < minimum_score
                or min(bottom, old_bottom) < 0.985 * height
                or bottom - top > 0.20 * height or top - old_top < 0.045 * height
                or abs(distance) > max(tolerance, 0.025 * height)):
            return None
        visible_bottom = min(height - 1, bottom)
        lower_point = top + 0.75 * (visible_bottom - top)
        lower_distance = cv2.pointPolygonTest(contour, (x, lower_point), True)
        if lower_distance >= -tolerance or cv2.pointPolygonTest(contour, (x, float(top)), True) <= 0:
            return None
        return {
            "rule": "person_lower_edge_exit", "position": "outside", "anchor": "lower_body",
            "anchor_px": [x, lower_point], "signed_distance_px": lower_distance,
            "center_distance_px": distance, "top_movement_px": top - old_top, "score_threshold": minimum_score,
        }

    def _observe(self, track, detection, now, contour, shortest_side, anchor):
        x, y = _anchor(detection["box"])
        if now > track.seen:
            ox, oy = _anchor(track.detection["box"])
            elapsed = now - track.seen
            track.vx = 0.35 * track.vx + 0.65 * (x - ox) / elapsed
            track.vy = 0.35 * track.vy + 0.65 * (y - oy) / elapsed
        box = detection["box"]
        position_y = (box[1] + box[3]) / 2 if anchor == "center" else y
        raw_anchor = (x, position_y)
        if self.anchor_alpha < 1 and track.filtered_anchor and not track.missed_observations:
            old_x, old_y = track.filtered_anchor
            x = old_x + self.anchor_alpha * (x - old_x)
            position_y = old_y + self.anchor_alpha * (position_y - old_y)
        track.filtered_anchor = (x, position_y)
        distance = cv2.pointPolygonTest(contour, (x, position_y), True)
        track.boundary_distance = distance
        tolerance = self.margin * shortest_side
        threshold = detection_threshold(detection, self.confidence, self.specialist_tc)
        eligible = detection["confidence"] >= threshold
        track.inside_samples = track.inside_samples + 1 if eligible and distance > tolerance else 0
        track.outside_samples = track.outside_samples + 1 if eligible and distance < -tolerance else 0
        entered = not track.armed and track.inside_samples >= self.confirmations
        if entered:
            track.armed = True
            track.armed_observation = (now, distance, detection["confidence"])
        strict_exit = track.armed and track.outside_samples >= self.confirmations
        adaptive = (self._early_exit(track, detection, now, distance, tolerance, shortest_side)
                    if self.arming == "adaptive" else None)
        lower_exit = (self._person_lower_edge(track, detection, now, contour, x, distance, tolerance, threshold)
                      if anchor == "center" and detection["cls"] == HUMAN and not entered
                      and not strict_exit and adaptive is None else None)
        prior = track.path[1]
        quick = (short_exit(track, prior, distance, now, tolerance, shortest_side, detection["confidence"],
                            self.early_confidence) if self.short_exit_enabled and not entered else None)
        if self.short_exit_enabled or self.possible_exit_enabled:
            track.path = ((None if track.missed_observations else prior),
                          Observation(now, x, position_y, distance) if eligible else None)
        exited = strict_exit or adaptive is not None or lower_exit is not None or quick is not None
        position = "inside" if distance > tolerance else "outside" if distance < -tolerance else "edge"
        trace = {"rule": "strict_exit" if strict_exit else "inside_confirmation" if entered else "tracking",
                 "mode": self.arming, "position": position, "anchor": anchor,
                 "anchor_px": [x, position_y], "signed_distance_px": distance, "margin_px": tolerance,
                 "score": detection["confidence"], "score_threshold": threshold,
                 "inside_samples": track.inside_samples, "outside_samples": track.outside_samples,
                 "required_samples": self.confirmations, "armed": track.armed}
        if adaptive is not None and not strict_exit:
            trace.update(adaptive)
        if lower_exit is not None:
            trace.update(lower_exit)
            position = "outside"
        if quick is not None and not (strict_exit or adaptive or lower_exit):
            trace.update(quick)
        if self.anchor_alpha < 1:
            trace["raw_anchor_px"] = list(raw_anchor)
        if track.armed_observation is not None:
            armed_at, armed_distance, armed_score = track.armed_observation
            trace["arming_observation"] = {
                "seconds_ago": now - armed_at, "inside_distance_px": armed_distance,
                "score": armed_score, "samples": self.confirmations,
            }
        track.detection, track.seen = detection, now
        if exited:
            track.armed = False
            track.inside_samples = track.outside_samples = 0
            track.armed_observation = None
            track.near_inside = track.early_distance = None
            track.early_outside_samples = 0
            track.early_inside_samples = 0
            track.path = (None, None)
        return position, entered, exited, trace

    def _match_tracks(self, candidates, now, shortest_side):
        track_keys = list(self.tracks)
        detection_indices = list(candidates)
        costs = {}
        for row, index in enumerate(detection_indices):
            for column, key in enumerate(track_keys):
                score = self._association(self.tracks[key], candidates[index], now, shortest_side)
                if score is not None:
                    costs[row, column] = score
        assignment = _minimum_cost_assignment(costs, len(detection_indices), len(track_keys))
        return {detection_indices[row]: self.tracks[track_keys[column]]
                for row, column in assignment.items()}

    def update(self, detections, frame_shape, now):
        self.possible_exits = []
        self.current_time = now
        height, width = frame_shape[:2]
        if self.frame_size != (width, height):
            self.reset()
            self.frame_size = width, height
            self.contour = self.boundary.contour(width, height)
        shortest_side = min(height, width)
        self.tracks = {key: track for key, track in self.tracks.items() if now - track.seen <= self.timeout}
        candidates = {index: det for index, det in enumerate(detections) if det["cls"] in self.groups}
        external = {}
        if self.assigner is None:
            assigned = self._match_tracks(candidates, now, shortest_side)
        else:
            external = self.assigner.assign(candidates)
            active = {track.external_id: track for track in self.tracks.values()}
            assigned = {index: active[key] for index, key in external.items() if key in active}
            candidates = {index: candidates[index] for index in external}
        used = {track.id for track in assigned.values()}
        for key in self.tracks.keys() - used:
            track = self.tracks[key]
            if self.possible_exit_enabled and not track.missed_observations:
                hint = forecast_exit(track, self.contour, now, self.margin * shortest_side, shortest_side)
                if hint:
                    self.possible_exits.append(hint)
            track.missed_observations += 1
            track.inside_samples = track.outside_samples = 0
            track.early_inside_samples = 0
            track.early_outside_samples = 0
            track.early_distance = None

        mapped, exits = list(detections), []
        for index, detection in candidates.items():
            track = assigned.get(index)
            if track is None:
                if detection["confidence"] < detection_threshold(detection, self.confidence, self.specialist_tc):
                    continue
                track = Track(self.next_id, detection, now, external_id=external.get(index))
                self.tracks[track.id] = track
                self.next_id += 1
            anchor = self.person_anchor if detection["cls"] == HUMAN else "feet"
            position, entered, exited, trace = self._observe(track, detection, now, self.contour, shortest_side, anchor)
            track.missed_observations = 0
            mapped[index] = {**detection, "track_id": track.id, "boundary_position": position,
                             "boundary_anchor": trace["anchor"], "boundary_entered": entered, "fence_trace": trace}
            if exited:
                exits.append(mapped[index])
        return mapped, exits

    def uncertain_wildlife_region(self, frame_shape, groups=(WILD,)):
        """Return a predicted box near the fence for a track that needs another look."""
        height, width = frame_shape[:2]
        shortest_side = min(height, width)
        candidates = []
        for track in self.tracks.values():
            if track.detection["cls"] not in groups:
                continue
            near_boundary = (track.boundary_distance is not None
                             and abs(track.boundary_distance) <= self.approach_margin * shortest_side)
            if not near_boundary or not (track.armed or track.missed_observations or track.near_inside is not None):
                continue
            elapsed = min(max(0.0, self.current_time - track.seen), 0.55)
            x_shift, y_shift = track.vx * elapsed, track.vy * elapsed
            box = track.detection["box"]
            projected = (box[0] + x_shift, box[1] + y_shift, box[2] + x_shift, box[3] + y_shift)
            candidates.append((track.missed_observations, track.detection["confidence"], projected))
        if not candidates:
            return None
        _, _, box = max(candidates, key=lambda item: (item[0], item[1]))
        return tuple(max(0, min(limit, value)) for value, limit in zip(box, (width, height, width, height)))
