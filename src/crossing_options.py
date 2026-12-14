"""Opt-in crossing refinements. Forecasts are review hints, never alerts."""

from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class Observation:
    time: float
    x: float
    y: float
    distance: float


def short_exit(track, previous, distance, now, tolerance, size, score, minimum_score):
    if (not track.armed or track.missed_observations or previous is None
            or not 0 < now - previous.time <= .75 or score < minimum_score
            or not 0 < previous.distance <= .08 * size):
        return None
    if distance >= -max(2 * tolerance, .03 * size):
        return None
    return {"rule": "short_observed_exit", "last_inside_distance_px": previous.distance,
            "gap_s": now - previous.time, "score_threshold": minimum_score}


def forecast_exit(track, contour, now, tolerance, size):
    first, last = track.path
    if not track.armed or first is None or last is None:
        return None
    gap = now - last.time
    step = last.time - first.time
    if (not 0 < gap <= .75 or not 0 < step <= .75 or not 0 <= last.distance <= .04 * size
            or first.distance - last.distance < max(tolerance, .01 * size)):
        return None
    scale = min(1.5, gap / step)
    x = last.x + scale * (last.x - first.x)
    y = last.y + scale * (last.y - first.y)
    if cv2.pointPolygonTest(contour, (x, y), True) >= -tolerance:
        return None
    return {"status": "POSSIBLE EXIT", "track_id": track.id, "label": track.detection["raw_label"],
            "last_point_px": [last.x, last.y], "projected_point_px": [x, y],
            "rule": "disappeared_near_edge", "gap_s": round(gap, 3)}
