"""Verify alert assignment is one-to-one in time and animal identity."""

import unittest
from math import log
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.classes import LIVESTOCK, UNKNOWN, WILD
from src.config import load_config
from src.confirm import TemporalConfirmer
from src.pipeline import inspect_frame
from src.specialist import SpecialistSupplement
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

    def test_negative_bound_uses_only_verified_intervals_and_pools_raw_exposure(self):
        ref = {**self.reference, "empty_intervals_seconds": [[4, 8], [12, 16]]}
        row = score_session(ref, [], [alarm(8, 1)])
        other = score_session({**ref, "empty_intervals_seconds": [[18, 20]]}, [], [])
        summary = aggregate([row, other])
        self.assertEqual(summary["negative_camera_seconds"], 10)
        self.assertEqual(summary["false_alerts"], 1)
        self.assertEqual(summary["negative_alerts"], 0)
        self.assertAlmostEqual(summary["negative_alerts_95pct_upper_per_camera_hour"], -log(0.05) * 360)

    def test_negative_only_replay_and_missing_exposure_are_distinct(self):
        ref = {"duration_s": 20, "events": [], "tracks": []}
        unknown = score_session(ref, [], [])
        self.assertIsNone(unknown["negative_alerts"])
        self.assertIsNone(unknown["negative_alerts_95pct_upper_per_camera_hour"])
        negative = score_session({**ref, "is_negative_only": True}, [], [alarm(4, 2)])
        self.assertEqual(negative["negative_camera_seconds"], 20)
        self.assertEqual(negative["negative_alerts"], 1)
        self.assertEqual(negative["negative_alerts_per_camera_hour"], 180)
        self.assertIsNone(negative["negative_alerts_95pct_upper_per_camera_hour"])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            score_session({**ref, "empty_intervals_seconds": [[0, 5], [4, 8]]}, [], [])

    def test_miss_review_distinguishes_detector_track_and_fence(self):
        self.reference["events"] = [{"id": "a", "last_inside_s": 1.0, "first_outside_s": 1.2}]
        inside = observed(1.0, (2, LEFT))
        cases = (
            (observed(1.5), "missing_detector_box"),
            ({**observed(1.5), "boxes": [{"box": LEFT}]}, "track_lost_or_changed"),
            (observed(1.5, (5, LEFT)), "track_lost_or_changed"),
            (observed(1.5, (2, LEFT)), "fence_rule_or_alert_timing"),
        )
        for outside, expected in cases:
            with self.subTest(expected=expected):
                row = score_session(self.reference, [inside, outside], [])
                self.assertEqual(row["event_review"][0]["likely_cause"], expected)

    def test_supplement_adds_deer_without_replacing_confirmed_livestock(self):
        def box(label, group, region, score):
            return {"raw_label": label, "cls": group, "box": region, "confidence": score}

        cow = box("cow", LIVESTOCK, (0, 0, 30, 30), 0.75)
        weak_bear = box("bear", WILD, (0, 55, 30, 85), 0.61)
        deer_on_cow = box("deer", WILD, cow["box"], 0.92)
        distant_deer = box("deer", WILD, (65, 20, 75, 30), 0.84)
        strong_bear = box("bear", WILD, (0, 55, 30, 85), 0.88)
        primary = Mock()
        primary.detect.return_value = [cow, weak_bear]
        specialist = Mock()
        specialist.detect.return_value = [deer_on_cow, distant_deer, strong_bear]
        cfg = load_config()
        original_weights = cfg["detector"]["weights"]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]) as build:
            model = SpecialistSupplement(cfg, image_size=416, specialist_path=Path("candidate.onnx"))
        self.assertCountEqual(model.detect(frame=None), [cow, {**distant_deer, "pass": "night_specialist"},
                                                         {**strong_bear, "pass": "night_specialist"}])
        self.assertEqual(cfg["detector"]["weights"], original_weights)
        self.assertEqual(build.call_args.args[0]["class_map"], {WILD: ["bear", "deer"]})

    def test_adaptive_rejects_overlapping_deer_at_a_subthreshold_cow_box(self):
        cow = {"raw_label": "cow", "cls": LIVESTOCK, "box": (0, 0, 30, 30), "confidence": 0.53}
        false_deer = {"raw_label": "deer", "cls": WILD, "box": (3, 4, 15, 20), "confidence": 0.66}
        primary = Mock()
        primary.detect.return_value = [cow]
        specialist = Mock()
        specialist.detect.return_value = [false_deer]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(load_config(), image_size=416, specialist_path=Path("candidate.onnx"),
                                         policy="adaptive")
        frame = np.zeros((72, 128, 3), dtype=np.uint8)
        for _ in range(5):
            self.assertEqual(model.detect(frame), [cow])
        self.assertEqual(specialist.detect.call_count, 2)
        self.assertEqual(model.analysis["cow_rejections"], 2)
        self.assertEqual(model.analysis["skipped_samples"], 3)
        frame[20:30, 60:80] = 180
        specialist.detect.return_value = [{**false_deer, "box": (60, 20, 80, 30)}]
        results = [model.detect(frame) for _ in range(model.scan_stride)]
        self.assertTrue(any(any(item["raw_label"] == "deer" for item in row) for row in results))
        self.assertIn(model.analysis["reason"], {"motion", "low_light"})

    def test_adaptive_rejects_bear_false_positive_covered_by_livestock(self):
        cow = {"raw_label": "cow", "cls": LIVESTOCK, "box": (0, 0, 30, 30), "confidence": 0.53}
        false_bear = {"raw_label": "bear", "cls": WILD, "box": (3, 4, 15, 20), "confidence": 0.81}
        primary, specialist = Mock(), Mock()
        primary.detect.return_value = [cow]
        specialist.detect.return_value = [false_bear]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(load_config(), image_size=416, specialist_path=Path("candidate.onnx"),
                                         policy="adaptive")
        frame = np.zeros((72, 128, 3), dtype=np.uint8)
        for _ in range(5):
            self.assertEqual(model.detect(frame), [cow])
        self.assertEqual(model.analysis["cow_rejections"], 2)

    def test_low_confidence_threshold_only_applies_to_specialist_deer(self):
        confirmer = TemporalConfirmer(confirm_frames=2, buffer_frames=3, accept_confidence=0.60,
                                      specialist_confidence_by_label={"deer": 0.20})
        specialist_deer = {"cls": WILD, "raw_label": "deer", "confidence": 0.35,
                           "pass": "night_specialist"}
        primary_deer = {"cls": WILD, "raw_label": "deer", "confidence": 0.35,
                        "pass": "full_frame"}
        self.assertEqual(confirmer.update([primary_deer]), set())
        self.assertEqual(confirmer.update([specialist_deer]), set())
        self.assertEqual(confirmer.update([specialist_deer]), {WILD})

    def test_specialist_bear_can_confirm_from_two_strong_sightings(self):
        confirmer = TemporalConfirmer(confirm_frames=3, buffer_frames=5, accept_confidence=0.60,
                                      specialist_confirm_frames_by_label={"bear": 2})
        bear = {"cls": WILD, "raw_label": "bear", "confidence": 0.75, "pass": "night_specialist"}
        self.assertEqual(confirmer.update([bear]), set())
        self.assertEqual(confirmer.update([bear]), {WILD})

    def test_zone_status_uses_specialist_threshold_after_confirmation(self):
        from src.zone import WatchZone

        deer = {"cls": WILD, "raw_label": "deer", "confidence": 0.35, "pass": "night_specialist",
                "box": (10, 10, 40, 50)}
        detector = Mock()
        detector.detect.return_value = [deer]
        detector.quality = Mock()
        confirmer = TemporalConfirmer(confirm_frames=3, buffer_frames=5, accept_confidence=0.60,
                                      specialist_confidence_by_label={"deer": 0.20})
        zone = WatchZone(left=0, top=0, right=1, bottom=1)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for _ in range(2):
            _, _, status, _, _ = inspect_frame(frame, detector, zone, confirmer)
            self.assertNotEqual(status, "WILDLIFE")
        _, confirmed, status, _, _ = inspect_frame(frame, detector, zone, confirmer)
        self.assertEqual(confirmed, {WILD})
        self.assertEqual(status, "WILDLIFE")

    def test_adaptive_rejects_specialist_bear_overlapping_primary_non_target(self):
        bird = {"raw_label": "bird", "cls": UNKNOWN, "box": (0, 0, 35, 40), "confidence": 0.48}
        false_bear = {"raw_label": "bear", "cls": WILD, "box": (2, 2, 25, 35), "confidence": 0.70}
        primary, specialist = Mock(), Mock()
        primary.detect.return_value = [bird]
        specialist.detect.return_value = [false_bear]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(load_config(), image_size=416, specialist_path=Path("candidate.onnx"),
                                         policy="adaptive")
        result = model.detect(np.zeros((72, 128, 3), dtype=np.uint8))
        self.assertEqual(result, [bird])
        self.assertEqual(model.analysis["rejected_boxes"][0]["reason"], "overlapping_primary_non_target")

    def test_fence_only_observations_are_visible_but_do_not_vote_for_zone_alerts(self):
        from src.explain import decision_trace
        from src.zone import WatchZone

        deer = {"cls": WILD, "raw_label": "deer", "confidence": .80, "pass": "night_specialist",
                "box": (10, 10, 40, 50), "fence_only": True}
        cow = {**deer, "cls": LIVESTOCK, "raw_label": "cow", "pass": "full_frame", "fence_only": False}
        detector = Mock()
        detector.detect.return_value = [deer, cow]
        confirmer = TemporalConfirmer(confirm_frames=1)
        zone = WatchZone(left=0, top=0, right=1, bottom=1)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        detections, confirmed, status, reason, _ = inspect_frame(frame, detector, zone, confirmer)
        self.assertTrue(detections[0]["fence_only"])
        self.assertEqual(confirmed, {LIVESTOCK})
        self.assertEqual(status, "LIVESTOCK")
        trace = decision_trace(detections, confirmed, status, reason, zone, confirmer, frame.shape)
        self.assertFalse(trace["detections"][0]["supports_zone_rule"])

    def test_uncertain_track_requests_a_bounded_specialist_crop(self):
        primary, specialist = Mock(), Mock()
        primary.detect.return_value = []
        specialist.detect.return_value = []
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(load_config(), image_size=416, specialist_path=Path("candidate.onnx"),
                                         specialist_size=832, policy="adaptive")
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        model.detect(frame)  # one startup/full-frame pass
        model.request_track_uncertainty((100, 100, 120, 120))
        model.detect(frame)  # scan interval has not elapsed
        model.detect(frame)  # high-detail crop is now due
        self.assertEqual(model.analysis["reason"], "track_uncertainty")
        self.assertEqual(model.analysis["scan_region"], "track_uncertainty")
        self.assertEqual(model.roi_scans, 1)
        self.assertEqual(specialist.detect.call_args.args[0].shape[:2], (128, 128))
        self.assertIsNone(model.pending_track_box)

    def test_fence_specialist_follows_nearby_wildlife_and_returns_to_probing(self):
        cfg = load_config()
        cfg["live"].update(boundary_mode="polygon", boundary_groups=[WILD],
                           boundary_points=[(0, 0), (.6, 0), (.6, 1), (0, 1)])
        deer = {"raw_label": "deer", "cls": WILD, "box": (60, 20, 80, 40), "confidence": .73}
        primary, specialist = Mock(), Mock()
        primary.detect.return_value = []
        specialist.detect.side_effect = [[deer], [{**deer, "confidence": .25}], [], [], []]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(cfg, image_size=416, specialist_path=Path("candidate.onnx"),
                                         specialist_size=640, policy="fence")
        frame = np.zeros((72, 128, 3), dtype=np.uint8)
        for _ in range(6):
            model.detect(frame)
        self.assertEqual(primary.detect.call_count, 6)
        self.assertEqual(specialist.detect.call_count, 5)
        self.assertEqual(model.analysis["reason"], "fence_probe")

    def test_fence_specialist_does_not_follow_a_deer_proposal_on_livestock(self):
        cfg = load_config()
        cfg["live"].update(boundary_mode="watch_zone", boundary_groups=[WILD])
        cow = {"raw_label": "cow", "cls": LIVESTOCK, "box": (5, 20, 25, 40), "confidence": .53}
        primary, specialist = Mock(), Mock()
        primary.detect.return_value = [cow]
        specialist.detect.return_value = [{**cow, "raw_label": "deer", "cls": WILD, "confidence": .80}]
        with patch("src.specialist.build_detector", side_effect=[primary, specialist]):
            model = SpecialistSupplement(cfg, image_size=416, specialist_path=Path("candidate.onnx"),
                                         policy="fence")
        frame = np.zeros((72, 128, 3), dtype=np.uint8)
        self.assertEqual(model.detect(frame), [cow])
        self.assertEqual(model.detect(frame), [cow])
        self.assertEqual(specialist.detect.call_count, 1)

    def test_fence_uses_one_auxiliary_detector_selected_from_the_source(self):
        cfg = load_config()
        cfg["live"].update(boundary_mode="watch_zone", boundary_groups=[WILD],
                           ir_fence_weights="models/infrared.onnx")
        primary, infrared, standard = Mock(), Mock(), Mock()
        primary.detect.return_value = []
        standard.detect.return_value = []
        infrared.detect.return_value = [
            {"raw_label": "animal", "cls": WILD, "confidence": .77, "box": (10, 20, 90, 65)},
            {"raw_label": "person", "cls": UNKNOWN, "confidence": .91, "box": (150, 20, 210, 65)},
        ]
        with patch("src.specialist.build_detector", side_effect=[primary, infrared, standard]) as build:
            model = SpecialistSupplement(cfg, image_size=416, specialist_path=Path("candidate.onnx"),
                                         specialist_size=640, policy="fence")
            self.assertEqual(build.call_count, 1)
            frame = np.full((270, 480, 3), 75, dtype=np.uint8)
            accepted = model.detect(frame)
            self.assertEqual(build.call_args.kwargs["image_size"], 352)
            self.assertEqual([(d["raw_label"], d["fence_only"]) for d in accepted], [("animal", True)])
            cow = {"raw_label": "cow", "cls": LIVESTOCK, "confidence": .55, "box": (10, 20, 90, 65)}
            primary.detect.return_value = [cow]
            self.assertEqual(model.detect(frame), [cow])
            self.assertEqual(build.call_count, 2)
            model.reset_motion()
            frame[:, :, 2] = 145
            model.detect(frame)
            self.assertEqual(build.call_args.kwargs["image_size"], 640)
            self.assertIs(model.specialist, standard)
        self.assertEqual(primary.detect.call_count, 3)

    def test_track_uncertainty_is_forwarded_through_the_zone_detector(self):
        from src.live_detector import ZoneDetector
        from src.zone import WatchZone

        wrapped = Mock()
        zone = WatchZone(left=0, top=0, right=1, bottom=1)
        detector = ZoneDetector(wrapped, zone, {"image_size": 416}, 5)
        detector.request_track_uncertainty((1, 2, 3, 4))
        wrapped.request_track_uncertainty.assert_called_once_with((1, 2, 3, 4))
