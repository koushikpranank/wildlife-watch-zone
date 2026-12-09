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
