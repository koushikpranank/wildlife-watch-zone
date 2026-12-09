"""Verify alert assignment is one-to-one in time and animal identity."""

import unittest

from scripts.crossing_metrics import aggregate, score_session


LEFT = [0.1, 0.2, 0.2, 0.3]
RIGHT = [0.6, 0.2, 0.7, 0.3]


def observed(seconds, *tracks):
    return {"seconds": seconds, "tracks": [{"track_id": track, "box": box} for track, box in tracks]}


def alarm(seconds, track):
    return {"status": "ANIMAL EXIT", "source_seconds": seconds, "track_id": track}


class CrossingMetricsTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "duration_s": 20, "max_gap_seconds": 2.0,
            "tracks": [{"id": "a", "keyframes": [[0, LEFT], [1, LEFT], [2, LEFT], [3, LEFT]]},
                       {"id": "b", "keyframes": [[0, RIGHT], [1, RIGHT], [2, RIGHT], [3, RIGHT]]}],
            "events": [{"id": "a", "first_outside_s": 1.2}, {"id": "b", "first_outside_s": 1.2}],
        }

    def test_two_simultaneous_alarms_resolve_to_different_animals(self):
        trace = [observed(1.0, (2, LEFT), (3, RIGHT)),
                 observed(1.5, (5, LEFT), (3, RIGHT)),
                 observed(2.0, (5, LEFT), (3, RIGHT))]
        row = score_session(self.reference, trace, [alarm(1.5, 5), alarm(1.5, 3), alarm(2.0, 5)])
        self.assertEqual(row["matched_exits"], 2)
        self.assertEqual(row["identity_switches"], 1)
        self.assertEqual(row["unmatched_alarms"], 1)
        self.assertEqual(row["false_alarms_per_camera_hour"], 180)
        self.assertEqual(aggregate([row])["median_delay_s"], 0.3)

    def test_early_alarm_and_unrelated_track_do_not_match(self):
        trace = [observed(1.0, (2, LEFT)), observed(2.0, (2, LEFT), (9, [0.8, 0.2, 0.9, 0.3]))]
        row = score_session(self.reference, trace, [alarm(1.0, 2), alarm(2.0, 9)])
        self.assertEqual(row["matched_exits"], 0)
        self.assertEqual(row["unmatched_alarms"], 2)
        self.assertIsNone(aggregate([row])["median_delay_s"])

    def test_hidden_ground_truth_does_not_interpolate_a_box(self):
        self.reference["tracks"][0]["keyframes"][1][1] = None
        row = score_session(self.reference, [observed(1.5, (2, LEFT), (3, RIGHT))], [alarm(1.5, 2)])
        self.assertEqual(row["labeled_track_samples"], 1)
        self.assertEqual(row["matched_exits"], 0)
