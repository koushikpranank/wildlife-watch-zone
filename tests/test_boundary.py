"""Verify polygon geometry and observed exits without a model dependency."""

import unittest

from src.animal_tracks import AnimalTracker
from src.boundary import Boundary
from src.classes import LIVESTOCK


def cow(x, *, score=0.9):
    return {"box": (x - 13, 30, x + 13, 75), "cls": LIVESTOCK, "raw_label": "cow", "confidence": score}


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        region = Boundary.from_percent_text("10,15\n55,15\n55,95\n10,95")
        self.tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6)

    def test_rejects_crossed_polygon(self):
        with self.assertRaises(ValueError):
            Boundary.from_percent_text("10,10\n90,90\n90,10\n10,90")

    def test_crossing_keeps_id_and_requires_two_outside_observations(self):
        emitted = []
        tracked_ids = set()
        for i, x in enumerate([35, 41, 47, 54, 59, 65, 70]):
            mapped, exits = self.tracker.update([cow(x), cow(93)], (100, 100, 3), i / 4)
            tracked_ids.add(mapped[0]["track_id"])
            emitted.extend((i, item["track_id"]) for item in exits)
        self.assertEqual(tracked_ids, {1})
        self.assertEqual(emitted, [(5, 1)])

    def test_lost_or_low_confidence_animal_does_not_trigger_exit(self):
        steps = [[cow(41)], [cow(47)], [], [cow(59, score=.49)], [cow(65)], [], [], [], [], [], [cow(74)], [cow(80)]]
        for i, detections in enumerate(steps):
            _, exits = self.tracker.update(detections, (100, 100, 3), i / 4)
            self.assertFalse(exits)

    def test_boundary_jitter_does_not_supply_outside_confirmations(self):
        for i, x in enumerate([44, 47, 53, 56, 55, 54, 57, 55, 58, 55]):
            _, exits = self.tracker.update([cow(x)], (100, 100, 3), i / 4)
            self.assertFalse(exits)


if __name__ == "__main__":
    unittest.main()
