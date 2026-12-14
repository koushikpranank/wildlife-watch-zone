"""Regressions for the engineering audit milestones."""

import unittest

from src.classes import LIVESTOCK, UNKNOWN, map_detection
from src.config import apply_model_profile, load_config


class Phase2Tests(unittest.TestCase):
    def test_stock_pet_mapping_and_custom_mapping(self):
        cfg = load_config()
        for profile in (None, "COCO"):
            if profile:
                apply_model_profile(cfg, profile)
            self.assertEqual(map_detection("cow", cfg["class_map"]), LIVESTOCK)
            for pet in ("dog", "cat"):
                self.assertEqual(map_detection(pet, cfg["class_map"]), UNKNOWN)
        self.assertEqual(map_detection("dog", {"livestock": ["dog"]}), LIVESTOCK)

    def test_capture_timing_distinguishes_sampling_gaps_from_expired_work(self):
        from src.live_timing import LiveTiming

        timing = LiveTiming(4)
        timing.complete(generation=1, received=1.0, skipped=2, analysis_seconds=.02, optional_passes=0)
        timing.discard(skipped=4)
        timing.complete(generation=1, received=1.75, skipped=1, analysis_seconds=.04, optional_passes=2)
        timing.complete(generation=2, received=8.0, skipped=0, analysis_seconds=.01, optional_passes=0)
        self.assertEqual(timing.snapshot(), {
            "frames_between_selections": 7, "expired_selections": 1, "long_analysis_gaps": 1,
            "longest_analysis_gap_ms": 750.0, "peak_detection_ms": 40.0, "additional_passes": 2,
        })

    def test_fast_exit_requires_a_visible_crossing_on_an_armed_track(self):
        from src.animal_tracks import AnimalTracker
        from src.boundary import Boundary

        fence = Boundary.from_percent_text("10,10\n55,10\n55,95\n10,95")
        for enabled in (False, True):
            tracker = AnimalTracker.from_settings(
                fence, {"boundary_groups": [LIVESTOCK], "boundary_short_exit": enabled}, .60, 4)
            for i, x in enumerate((38, 43, 52, 61)):
                _, events = tracker.update([self.cow(x)], (100, 100, 3), i / 4)
            self.assertEqual(len(events), int(enabled))
            if enabled:
                self.assertEqual(events[0]["fence_trace"]["rule"], "short_observed_exit")

    def test_hidden_trajectory_is_a_review_hint_and_reset_drops_it(self):
        from src.animal_tracks import AnimalTracker
        from src.boundary import Boundary

        fence = Boundary.from_percent_text("10,10\n55,10\n55,95\n10,95")
        tracker = AnimalTracker.from_settings(
            fence, {"boundary_groups": [LIVESTOCK], "boundary_possible_exit": True}, .60, 4)
        for i, x in enumerate((38, 43, 50, 54)):
            tracked, _ = tracker.update([self.cow(x)], (100, 100, 3), i / 4)
        _, exits = tracker.update([], (100, 100, 3), 1.0)
        self.assertEqual(exits, [])
        self.assertEqual(tracker.possible_exits[0]["track_id"], tracked[0]["track_id"])
        _, exits = tracker.update([self.cow(60)], (100, 100, 3), 1.25)
        self.assertEqual(exits, [])
        self.assertEqual(tracker.possible_exits, [])
        tracker.reset()
        tracker.update([], (100, 100, 3), 1.50)
        self.assertEqual(tracker.possible_exits, [])

    @staticmethod
    def cow(x):
        return {"box": (x - 13, 30, x + 13, 75), "cls": LIVESTOCK, "raw_label": "cow", "confidence": .92}

    def test_trace_budget_keeps_complete_records_and_handles_full_disk(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from src.live_storage import DecisionTraceWriter

        with TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.jsonl"
            output = DecisionTraceWriter(path, limit_bytes=15)
            output.append({"a": 1})
            output.append({"a": 2})
            self.assertEqual(path.read_bytes(), b'{"a": 1}\n')
            self.assertEqual(output.snapshot()["state"], "limit_reached")
            self.assertEqual(output.snapshot()["omitted_decisions"], 1)
            unlimited = DecisionTraceWriter(path)
            with patch.object(Path, "open", side_effect=OSError("disk is full")):
                unlimited.append({"a": 3})
            self.assertEqual(unlimited.snapshot()["state"], "write_error")
            self.assertEqual(unlimited.snapshot()["omitted_decisions"], 1)

    def test_storage_inventory_ignores_unowned_folders_and_never_removes_files(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from scripts.review_storage import inventory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "live" / "a0b1c2d3e4f5"
            run.mkdir(parents=True)
            trace = run / "decisions.jsonl"
            trace.write_bytes(b"abc")
            (root / "live" / "notes").mkdir()
            outside = root / "outside"
            outside.write_bytes(b"unowned")
            try:
                (run / "outside.jpg").symlink_to(outside)
            except OSError:
                # On Windows, creating symlinks may require a separate privilege.
                pass
            result = inventory(root)
            self.assertEqual(result["total_bytes"], 3)
            self.assertEqual(result["runs"][0]["bytes_by_extension"], {".jsonl": 3})
            self.assertEqual(trace.read_bytes(), b"abc")

    def test_multifeed_admission_is_optional_and_rejects_oversubscription(self):
        from scripts.run_feeds import check_admission

        check_admission(3, None)
        check_admission(2, 2)
        with self.assertRaisesRegex(ValueError, "3 feeds"):
            check_admission(3, 2)

    def test_condition_exposure_counts_zero_error_sessions(self):
        from scripts.crossing_review import condition_exposure

        references = {
            "clear": {"conditions": ["daylight"], "duration_s": 30, "events": [{"id": "a"}]},
            "dark": {"conditions": ["infrared", "blur"], "duration_s": 60, "events": []},
        }
        rows = condition_exposure([{"session": "clear"}, {"session": "dark"}], references)
        self.assertEqual(rows["daylight"], (30, 1))
        self.assertEqual(rows["infrared"], (60, 0))
        self.assertEqual(rows["blur"], (60, 0))
