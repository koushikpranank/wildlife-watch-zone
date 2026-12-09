"""A rectangular watch zone defined as fractions of the source frame."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WatchZone:
    left: float = 0
    top: float = 0
    right: float = 1
    bottom: float = 1

    def __post_init__(self):
        if not (0 <= self.left < self.right <= 1 and 0 <= self.top < self.bottom <= 1):
            raise ValueError("The watch zone must have positive width and height within the frame.")

    def contains(self, box, frame_shape):
        """Use the bottom center of an object's box as its position."""
        h, w = frame_shape[:2]
        x1, _, x2, y2 = box
        x = (x1 + x2) / (2 * w)
        y = y2 / h
        return self.left <= x <= self.right and self.top <= y <= self.bottom

    def pixel_bounds(self, width, height):
        return (
            (round(self.left * (width - 1)), round(self.top * (height - 1))),
            (round(self.right * (width - 1)), round(self.bottom * (height - 1))),
        )

    def as_row(self):
        return f"{self.left:g},{self.top:g},{self.right:g},{self.bottom:g}"
