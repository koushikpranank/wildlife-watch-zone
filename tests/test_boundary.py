"""Verify polygon geometry and observed exits without a model dependency."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.animal_tracks import AnimalTracker, _minimum_cost_assignment
from src.boundary import Boundary, suggest_edge
from src.classes import HUMAN, LIVESTOCK


def cow(x, *, score=0.9):
    return {"box": (x - 13, 30, x + 13, 75), "cls": LIVESTOCK, "raw_label": "cow", "confidence": score}


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        region = Boundary.from_percent_text("10,15\n55,15\n55,95\n10,95")
        self.tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6)

    def test_rejects_crossed_polygon(self):
        with self.assertRaises(ValueError):
            Boundary.from_percent_text("10,10\n90,90\n90,10\n10,90")

    def test_suggestion_aligns_to_nearby_rail_and_ignores_distant_line(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.line(frame, (0, 142), (399, 142), (210, 210, 210), 2)
        cv2.line(frame, (0, 45), (399, 45), (255, 255, 255), 3)
        boundary = Boundary(((0.1, 0.5), (0.9, 0.5), (0.9, 0.9), (0.1, 0.9)))
        result = suggest_edge(frame, boundary, 0)
        self.assertIsNotNone(result)
        self.assertLess(abs(result.points[0][1] - 142 / 299), 0.02)
        self.assertTrue(np.allclose(result.points[2:], boundary.points[2:]))
        segment = np.array([[40, 142, 360, 142]], dtype=np.int32)
        for lines in (segment, segment.reshape(1, 1, 4)):
            with self.subTest(shape=lines.shape), patch("src.boundary.cv2.HoughLinesP", return_value=lines):
                suggested = suggest_edge(frame, boundary, 0)
                self.assertIsNotNone(suggested)
                self.assertAlmostEqual(suggested.points[0][1], 142 / 299, places=4)

    def test_suggestion_leaves_blank_view_for_manual_placement(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        boundary = Boundary(((0.1, 0.5), (0.9, 0.5), (0.9, 0.9), (0.1, 0.9)))
        self.assertIsNone(suggest_edge(frame, boundary, 0))

    def test_crossing_keeps_id_and_requires_two_outside_observations(self):
        emitted = []
        tracked_ids = set()
        for i, x in enumerate([35, 41, 47, 54, 59, 65, 70]):
            mapped, exits = self.tracker.update([cow(x), cow(93)], (100, 100, 3), i / 4)
            tracked_ids.add(mapped[0]["track_id"])
            emitted.extend((i, item["track_id"]) for item in exits)
        self.assertEqual(tracked_ids, {1})
        self.assertEqual(emitted, [(5, 1)])

    def test_global_assignment_avoids_greedy_identity_collision(self):
        # Greedy pairing takes row 0 -> column 0 (cost 1), leaving row 1
        # with the much worse column 1. The global assignment is lower cost.
        costs = {(0, 0): 1.0, (0, 1): 2.0, (1, 0): 1.1, (1, 1): 100.0}
        self.assertEqual(_minimum_cost_assignment(costs, 2, 2), {0: 1, 1: 0})

    def test_uncertain_near_boundary_wildlife_returns_a_crop_region(self):
        from src.classes import WILD

        boundary = Boundary.from_percent_text("0,50\n100,50\n100,100\n0,100")
        tracker = AnimalTracker(boundary, groups=[WILD], confidence=0.5)
        animal = {"box": (100, 35, 140, 55), "cls": WILD, "raw_label": "bear", "confidence": 0.8}
        tracker.update([animal], (200, 300, 3), 1.0)
        track = tracker.tracks[1]
        track.armed = True
        track.boundary_distance = 3
        self.assertEqual(tracker.uncertain_wildlife_region((200, 300, 3)), animal["box"])
        track.armed = False
        track.boundary_distance = 3
        track.missed_observations = 1
        self.assertEqual(tracker.uncertain_wildlife_region((200, 300, 3)), animal["box"])

    def test_lost_or_low_confidence_animal_does_not_trigger_exit(self):
        steps = [[cow(41)], [cow(47)], [], [cow(59, score=.49)], [cow(65)], [], [], [], [], [], [cow(74)], [cow(80)]]
        for i, detections in enumerate(steps):
            _, exits = self.tracker.update(detections, (100, 100, 3), i / 4)
            self.assertFalse(exits)

    def test_boundary_jitter_does_not_supply_outside_confirmations(self):
        for i, x in enumerate([44, 47, 53, 56, 55, 54, 57, 55, 58, 55]):
            _, exits = self.tracker.update([cow(x)], (100, 100, 3), i / 4)
            self.assertFalse(exits)

    def test_clipped_person_moving_down_can_exit_on_the_last_visible_frame(self):
        boundary = Boundary.from_percent_text("34,26\n72,26\n75,95.4\n35,95.4")
        boxes = [(350, 319, 1477, 1071), (349, 316, 1478, 1071),
                 (422, 400, 1424, 1070), (593, 589, 1278, 1079), (791, 804, 1106, 1078),
                 (966, 970, 1113, 1080)]
        for case in ("crossing", "disappears", "stays_inside"):
            with self.subTest(case=case):
                tracker = AnimalTracker(boundary, groups=[HUMAN], confidence=0.6)
                exits = []
                last_boxes = {"crossing": [boxes[-1]], "disappears": [None], "stays_inside": [boxes[-2]]}[case]
                for i, box in enumerate([*boxes[:-1], *last_boxes, None, None]):
                    detections = [] if box is None else [{
                        "box": box, "cls": HUMAN, "raw_label": "person", "confidence": 0.58 if i == 5 else 0.9,
                    }]
                    _, events = tracker.update(detections, (1080, 1920, 3), i / 3)
                    exits.extend(events)
                if case == "crossing":
                    self.assertEqual(len(exits), 1)
                    self.assertEqual(exits[0]["track_id"], 1)
                    self.assertEqual(exits[0]["boundary_position"], "outside")
                    self.assertEqual(exits[0]["fence_trace"]["rule"], "person_lower_edge_exit")
                else:
                    self.assertFalse(exits)

    def test_adaptive_arms_on_the_infrared_trajectory(self):
        region = Boundary.from_percent_text("0,62\n100,62\n100,100\n0,100")
        shape = (720, 1280, 3)
        detections = [{"box": (150, 5, 490, bottom), "cls": LIVESTOCK, "raw_label": "cow", "confidence": score}
                      for bottom, score in [(453, 0.736), (446, 0.950), (402, 0.896), (389, 0.920)]]
        for mode, expected in (("strict", []), ("adaptive", [2])):
            tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6, arming=mode)
            fired = []
            for i, detection in enumerate(detections):
                _, exits = tracker.update([detection], shape, i / 3)
                if exits:
                    fired.append(i)
            self.assertEqual(fired, expected)

    def test_adaptive_rejects_outside_entry_and_edge_jitter(self):
        region = Boundary.from_percent_text("10,15\n55,15\n55,95\n10,95")
        for positions in ([56, 60, 64, 65], [54, 56, 55, 57, 54, 56], [54, 58, 57, 56]):
            tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6, arming="adaptive")
            for i, x in enumerate(positions):
                _, exits = tracker.update([cow(x)], (100, 100, 3), i / 4)
                self.assertFalse(exits)

    def test_adaptive_accepts_a_decisive_outside_jump_from_two_observed_edge_positions(self):
        region = Boundary.from_percent_text("0,62\n100,62\n100,100\n0,100")
        tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6, arming="adaptive")
        for i, bottom in enumerate([448, 450, 402, 389]):
            detection = {"box": (150, 5, 490, bottom), "cls": LIVESTOCK, "raw_label": "cow", "confidence": 0.9}
            _, exits = tracker.update([detection], (720, 1280, 3), i / 3)
            self.assertEqual(bool(exits), i == 2)

    def test_adaptive_requires_high_confidence_before_and_after_crossing(self):
        region = Boundary.from_percent_text("10,15\n55,15\n55,95\n10,95")
        for values in ([(54, 0.68), (59, 0.9), (65, 0.9)], [(54, 0.9), (59, 0.68), (65, 0.9)]):
            tracker = AnimalTracker(region, groups=[LIVESTOCK], confidence=0.6, arming="adaptive")
            for i, (x, score) in enumerate(values):
                _, exits = tracker.update([cow(x, score=score)], (100, 100, 3), i / 4)
                self.assertFalse(exits)


if __name__ == "__main__":
    unittest.main()
