"""A camera boundary and a guide for marking it on a reference frame."""

from dataclasses import dataclass

import cv2
import numpy as np


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a, b, c, d):
    for axis in (0, 1):
        if max(min(a[axis], b[axis]), min(c[axis], d[axis])) > min(max(a[axis], b[axis]), max(c[axis], d[axis])):
            return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


@dataclass(frozen=True)
class Boundary:
    points: tuple

    def __post_init__(self):
        points = tuple(tuple(point) for point in self.points)
        if not 3 <= len(points) <= 16 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Mark 3 to 16 boundary points within the image.")
        if len(set(points)) != len(points):
            raise ValueError("Each boundary point must be different.")
        edges = list(zip(points, (*points[1:], points[0])))
        if any(_intersects(a, b, c, d) for i, (a, b) in enumerate(edges) for c, d in edges[i + 1:]
               if not {a, b} & {c, d}):
            raise ValueError("Enter the points in order around the boundary without crossing sides.")
        if abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)) < 0.002:
            raise ValueError("Mark a boundary with a visible area.")
        object.__setattr__(self, "points", points)

    @classmethod
    def from_zone(cls, zone):
        return cls(((zone.left, zone.top), (zone.right, zone.top),
                    (zone.right, zone.bottom), (zone.left, zone.bottom)))

    @classmethod
    def from_settings(cls, settings, zone):
        mode = settings.get("boundary_mode", "off")
        if mode == "polygon":
            return cls(settings.get("boundary_points", ()))
        if mode == "watch_zone":
            return cls.from_zone(zone)
        if mode != "off":
            raise ValueError("Choose off, watch_zone, or polygon for the boundary.")
        return None

    @classmethod
    def from_percent_text(cls, value):
        try:
            points = [tuple(float(v) / 100 for v in pair.split(","))
                      for pair in value.splitlines() if pair.strip()]
        except ValueError as exc:
            raise ValueError("Enter one x,y pair per line, measured in percent.") from exc
        return cls(points)

    def contour(self, width, height):
        return np.asarray([(x * width, y * height) for x, y in self.points], dtype=np.float32)

    def as_row(self):
        return " ".join(f"{x:g},{y:g}" for x, y in self.points)


def draw_boundary(image, boundary, color=(119, 228, 147)):
    height, width = image.shape[:2]
    contour = np.rint(boundary.contour(width - 1, height - 1)).astype(np.int32)
    cv2.polylines(image, [contour], True, color, 2, cv2.LINE_AA)
    for index, (x, y) in enumerate(contour, 1):
        cv2.circle(image, (x, y), 4, color, -1, cv2.LINE_AA)
        cv2.putText(image, str(index), (max(0, x - 9), max(11, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
    return image


def suggest_edge(frame, boundary, side, limit=960):
    """Align one marked side with a nearby, similarly oriented image line."""
    height, width = frame.shape[:2]
    scale = min(1, limit / max(height, width))
    width, height = max(2, round(width * scale)), max(2, round(height * scale))
    vertices = boundary.contour(width - 1, height - 1)
    start = vertices[side]
    end = vertices[(side + 1) % len(vertices)]
    span = float(np.linalg.norm(end - start))
    if span < 25:
        return None
    direction = (end - start) / span
    normal = np.array([-direction[1], direction[0]])
    tolerance = max(5, min(width, height) * 0.06)
    picture = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120, L2gradient=True)
    corridor = np.array([start + normal * tolerance, end + normal * tolerance,
                         end - normal * tolerance, start - normal * tolerance])
    mask = np.zeros_like(edges)
    cv2.fillConvexPoly(mask, np.rint(corridor).astype(np.int32), 255)
    lines = cv2.HoughLinesP(cv2.bitwise_and(edges, mask), 1, np.pi / 180,
                            threshold=max(12, round(span * 0.14)),
                            minLineLength=max(18, round(span * 0.35)), maxLineGap=10)
    if lines is None:
        return None
    candidates = []
    for line in lines.reshape(-1, 2, 2):
        points = line - start
        along, offsets = points @ direction, points @ normal
        travel = along[1] - along[0]
        if abs(travel) < span * 0.35:
            continue
        slope = (offsets[1] - offsets[0]) / travel
        offset = offsets[0] - slope * along[0]
        end_offset = offset + span * slope
        if abs(slope) > 0.14 or max(abs(offset), abs(end_offset)) > tolerance:
            continue
        fitted = list(boundary.points)
        fitted[side] = tuple(((start + normal * offset) / (width - 1, height - 1)).round(5))
        fitted[(side + 1) % len(vertices)] = tuple(((end + normal * end_offset) / (width - 1, height - 1)).round(5))
        try:
            suggestion = Boundary(tuple(fitted))
        except ValueError:
            continue
        score = abs(travel) / span - (abs(offset) + abs(end_offset)) / (4 * tolerance)
        candidates.append((score, suggestion))
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def edge_guide(frame, boundary, limit=960):
    """Highlight strong intensity changes to help a person place the boundary."""
    height, width = frame.shape[:2]
    scale = min(1, limit / max(height, width))
    picture = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 140, L2gradient=True)
    guide = (picture * 0.36).astype(np.uint8)
    guide[edges > 0] = (184, 174, 160)
    return draw_boundary(guide, boundary)
