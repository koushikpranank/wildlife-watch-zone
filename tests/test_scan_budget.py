"""Verify equal scan exposure and detector-free tracker ablations."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.crossing_metrics import aggregate, score_session
from scripts.evaluate_crossings import main
from src.scan_budget import ScanBudget, periodic_deadlines


class ScanBudgetTests(unittest.TestCase):
    def test_selective_slots_keep_the_same_count_with_a_partial_final_slot(self):
        deadlines = periodic_deadlines(range(0, 4000, 250), 3600)
        self.assertEqual(deadlines, [0, 1000, 2000, 3000])
        periodic = ScanBudget("periodic_aux", 3600, deadlines)
        selective = ScanBudget("selective_recheck", 3600, deadlines)
        periodic_times = []
        selective_times = []
        for timestamp in range(0, 4000, 250):
            if periodic.claim(timestamp, "ir"):
                periodic_times.append(timestamp)
            if selective.claim(timestamp, "fence_proximity" if timestamp == 250 else None):
                selective_times.append(timestamp)
        self.assertEqual(periodic_times, [0, 1000, 2000, 3000])
        self.assertEqual(selective_times, [0, 250, 2000, 3000])
        self.assertEqual(periodic.used, selective.used)

    def test_rolling_cap_is_shared_by_all_triggers(self):
        deadlines = [0, 1_800_000, 3_600_000, 5_400_000]
        budget = ScanBudget("selective_recheck", 2, deadlines)
        self.assertEqual(budget.claim(0, None), "fallback_sweep")
        self.assertEqual(budget.claim(1, "ir"), "ir")
        self.assertIsNone(budget.claim(1_800_000, "low_track_confidence"))
        self.assertIsNone(budget.claim(3_599_999, "fence_proximity"))
        self.assertEqual(budget.claim(3_600_000, None), "fallback_sweep")
        self.assertEqual(budget.claim(3_600_001, "fence_proximity"), "fence_proximity")
        self.assertEqual(budget.used, 4)

    def test_zero_budget_and_coco_only_never_issue_scans(self):
        for schedule, cap in (("coco_only", 2), ("periodic_aux", 0), ("selective_recheck", 0)):
            with self.subTest(schedule=schedule):
                budget = ScanBudget(schedule, cap, [0, 1_000])
                self.assertIsNone(budget.claim(0, "ir"))
                self.assertIsNone(budget.claim(1_000, "fence_proximity"))
                self.assertEqual(budget.used, 0)

    def test_disallowed_trigger_and_backwards_time_are_rejected(self):
        budget = ScanBudget("selective_recheck", 1, [1000])
        with self.assertRaises(ValueError):
            budget.claim(10, "motion")
        budget.claim(20, None)
        with self.assertRaises(ValueError):
            budget.claim(19, None)

    def test_equal_counts_across_hour_boundaries_on_an_irregular_frame_grid(self):
        timestamps = range(0, 7_604_819, 121)
        deadlines = periodic_deadlines(timestamps, 16)
        periodic = ScanBudget("periodic_aux", 16, deadlines)
        selective = ScanBudget("selective_recheck", 16, deadlines)
        selective_times = []
        for timestamp in timestamps:
            periodic.claim(timestamp, None)
            trigger = "ir" if timestamp % 11 else None
            if selective.claim(timestamp, trigger):
                selective_times.append(timestamp)
        self.assertEqual(periodic.used, selective.used)
        self.assertEqual(selective.used, len(deadlines))
        self.assertTrue(all(right - left >= 3_600_000
                            for left, right in zip(selective_times, selective_times[16:])))

    def test_fence_switch_scoring_uses_reference_anchor_and_pooled_latency(self):
        reference = {
            "duration_s": 3,
            "boundary": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.9], [0.1, 0.9]],
            "tracks": [{"id": "deer", "keyframes": [
                [0, [0.3, 0.2, 0.5, 0.5]], [1, [0.4, 0.2, 0.6, 0.5]],
                [2, [0.7, 0.2, 0.9, 0.5]],
            ]}],
            "events": [{"id": "deer", "last_inside_s": 0, "first_outside_s": 1.5}],
        }
        trace = [
            {"seconds": seconds, "frame_size": [100, 100], "tracks": [
                {"track_id": predicted, "box": box},
            ]}
            for predicted, (seconds, box) in enumerate(reference["tracks"][0]["keyframes"], 1)
        ]
        row = score_session(reference, trace, [
            {"status": "ANIMAL EXIT", "source_seconds": 2, "track_id": 3},
            {"status": "ANIMAL EXIT", "source_seconds": 2, "track_id": 99},
        ], fence_buffer=0.02)
        self.assertEqual(row["identity_switches"], 2)
        self.assertEqual(row["fence_id_switches"], 1)
        self.assertEqual(row["fence_switch_events"][0]["reference_id"], "deer")
        run = aggregate([row])
        self.assertEqual(run["false_alerts"], 1)
        self.assertEqual(run["latency_median_ms"], 500)
        self.assertEqual(run["latency_p95_ms"], 500)


class ExperimentCliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.weights = self.root / "yolov8n.onnx"
        self.aux_weights = self.root / "aux.onnx"
        self.media = self.root / "clip.avi"
        self.manifest = self.root / "manifest.json"
        for path in (self.weights, self.aux_weights, self.media):
            path.write_bytes(path.name.encode())
        self.manifest.write_text(json.dumps({"sessions": [{
            "id": "clip", "file": self.media.name, "site": "forest",
            "lighting_mode": "day", "duration_s": 4, "frame_count": 12,
            "boundary": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.9], [0.1, 0.9]],
            "tracks": [], "events": [],
        }]}), encoding="utf-8")
        self.detection = {"box": (45, 25, 55, 65), "cls": "wild_animal",
                          "raw_label": "bear", "confidence": 0.91}

    def capture(self, _path):
        result = Mock()
        result.isOpened.return_value = True
        result.get.return_value = 3
        ramp = np.broadcast_to(np.arange(100, dtype=np.uint8)[None, :, None] * 2, (100, 100, 3))
        result.read.side_effect = [
            (True, ramp + index) for index in range(12)
        ] + [(False, None)]
        return result

    def run_cli(self, output, *options):
        with redirect_stdout(io.StringIO()):
            main([str(self.manifest), str(self.root), "--model", f"coco={self.weights}",
                  "--output", str(self.root / output), "--primary-cache",
                  str(self.root / "cache"), *options])
        return json.loads((self.root / output / "summary.json").read_text())

    @patch("scripts.crossing_experiment.cv2.VideoCapture")
    @patch("scripts.crossing_experiment.build_auxiliary")
    @patch("scripts.crossing_experiment.build_detector")
    def test_periodic_and_selective_cli_execute_the_same_number_of_calls(self, primary, aux, video):
        video.side_effect = self.capture
        primary.return_value.detect.return_value = [self.detection]
        called_on = []

        def auxiliary(frame, primary_detections):
            called_on.append(int(frame[0, 0, 0]))
            return primary_detections

        aux.return_value = auxiliary
        options = ("--max-aux-scans-per-hour", "3600", "--night-specialist", str(self.aux_weights))
        periodic = self.run_cli("periodic", "--schedule", "periodic_aux", *options)
        self.assertEqual(called_on, [0, 3, 6, 9])
        called_on.clear()
        selective = self.run_cli("selective", "--schedule", "selective_recheck", *options)
        self.assertEqual(called_on, [0, 1, 4, 7])
        self.assertEqual(primary.return_value.detect.call_count, 12)
        for summary in (periodic, selective):
            self.assertEqual(summary["models"]["coco"]["metrics"]["aux_scans_used"], 4)
            self.assertEqual(summary["models"]["coco"]["metrics"]["fence_id_switches"], 0)
            self.assertIsNone(summary["models"]["coco"]["metrics"]["latency_p95_ms"])
        aux.reset_mock()
        aux.side_effect = AssertionError("tracker replay started a cached auxiliary detector")
        video.reset_mock()
        video.side_effect = AssertionError("tracker replay decoded cached video")
        replayed = self.run_cli("iou", "--tracker", "iou_only",
                                "--schedule", "selective_recheck", *options)
        self.assertEqual(replayed["models"]["coco"]["metrics"]["aux_scans_used"], 4)
        aux.assert_not_called()
        video.assert_not_called()

    @patch("scripts.crossing_experiment.cv2.VideoCapture")
    @patch("scripts.crossing_experiment.build_detector")
    def test_tracker_ablations_replay_the_cache_without_inference_or_decode(self, primary, video):
        video.side_effect = self.capture
        primary.return_value.detect.return_value = [self.detection]
        initial = self.run_cli("initial", "--tracker", "current")
        self.assertEqual(initial["models"]["coco"]["metrics"]["aux_scans_used"], 0)
        self.assertEqual(primary.return_value.detect.call_count, 12)
        primary.reset_mock()
        primary.side_effect = AssertionError("tracker replay started a detector")
        video.reset_mock()
        video.side_effect = AssertionError("tracker replay decoded video")

        class Detections(SimpleNamespace):
            pass

        class ByteTrack:
            def __init__(self, **kwargs):
                self.calls = 0

            def update_with_detections(self, observations):
                self.calls += 1
                return Detections(data=observations.data, tracker_id=np.ones(len(observations.xyxy), dtype=int))

        backend = SimpleNamespace(ByteTrack=Mock(side_effect=ByteTrack), Detections=Detections)
        with patch.dict(sys.modules, {"supervision": backend}):
            result = self.run_cli("trackers", "--tracker", "current", "--tracker", "iou_only",
                                  "--tracker", "bytetrack")
        self.assertEqual(set(result["models"]), {"coco-current", "coco-iou_only", "coco-bytetrack"})
        primary.assert_not_called()
        video.assert_not_called()
        self.assertTrue(backend.ByteTrack.called)


if __name__ == "__main__":
    unittest.main()
