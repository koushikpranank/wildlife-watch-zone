"""Regression checks for the portable benchmark without models or camera access."""

from collections import Counter
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep
import unittest
from unittest.mock import patch

from scripts.benchmark_windows import _summarize, main, read_holdout, write_reports
from scripts.windows_benchmark_replay import LATENCIES, PacedCapture, sample_indices
from scripts.windows_benchmark_resources import ProcessSamples


class BenchmarkWindowsTests(unittest.TestCase):
    def test_help_and_dry_run_need_no_site_packages(self):
        script = Path(__file__).resolve().parents[1] / "scripts/benchmark_windows.py"
        with TemporaryDirectory() as directory:
            for flags in (["--help"], ["--dry-run", "--dataset", directory]):
                result = subprocess.run([sys.executable, "-S", str(script), *flags],
                                        check=True, text=True, capture_output=True, cwd=directory)
                if flags[0] == "--dry-run":
                    plan = json.loads(result.stdout)
                    self.assertEqual(plan["settings"]["execution_provider"], "CPUExecutionProvider")
                    self.assertEqual(plan["status"], "holdout_manifest_missing")
            self.assertFalse((Path(directory) / "results").exists())

    def test_holdout_resolves_annotations_and_checks_site_leakage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "manifests"
            manifests.mkdir()
            for clip in ("holdout.avi", "tuning.avi"):
                (root / clip).touch()
            (root / "holdout-labels.json").write_text(json.dumps({
                "events": [{"track_id": None, "lighting_mode": "ir", "is_negative_only": True,
                            "crossing_frame": None, "crossing_timestamp": None}],
                "boundary": [[0, 0], [1, 0], [1, 1]],
            }), encoding="utf-8")
            holdout = {"id": "h", "camera_site_id": "site-A", "source_clip_id": None,
                       "annotation": "holdout-labels.json", "file": "holdout.avi"}
            tuning = {"id": "t", "camera_site_id": "site-B", "source_clip_id": None,
                      "events": [], "file": "tuning.avi"}
            (manifests / "holdout.json").write_text(json.dumps({"sessions": [holdout]}), encoding="utf-8")
            tuning_file = manifests / "tuning.json"
            tuning_file.write_text(json.dumps({"sessions": [tuning]}), encoding="utf-8")
            clip, = read_holdout(root.resolve())
            self.assertEqual(clip["lighting_mode"], "ir")
            self.assertEqual(clip["reference"]["events"], [])
            self.assertTrue(clip["reference"]["is_negative_only"])
            tuning["camera_site_id"] = "SITE-a"
            tuning_file.write_text(json.dumps({"sessions": [tuning]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "camera_site_id leakage"):
                read_holdout(root.resolve())

    def test_latest_slot_discards_when_consumer_lags_and_tracks_sampling_skips(self):
        first_consumed = Event()

        class Capture:
            decoded = 0

            def read(self):
                self.decoded += 1
                if self.decoded == 2:
                    first_consumed.wait(timeout=2)
                return self.decoded <= 10, None

        capture = PacedCapture(Capture(), fps=1000, target_fps=500)
        iterator = iter(capture)
        first = next(iterator)
        first_consumed.set()
        self.assertTrue(capture.done.wait(timeout=2))
        remaining = list(iterator)
        self.assertEqual(capture.decoded, 10)
        self.assertEqual(capture.selected, 5)
        self.assertLessEqual(len(remaining) + 1, 2)
        self.assertEqual(remaining[-1][0], 0.008)
        self.assertLessEqual(first[2], first[3])
        self.assertEqual(list(sample_indices(25, 3, 26)), [0, 9, 17, 25])

    def test_frame_limit_stops_source_reads_at_the_cap(self):
        class Capture:
            decoded = 0

            def read(self):
                self.decoded += 1
                return True, None

        source = Capture()
        capture = PacedCapture(source, fps=1000, target_fps=500, frame_limit=30)
        list(capture)
        self.assertEqual(source.decoded, 30)
        self.assertEqual(capture.selected, 15)

    def test_bounded_dry_run_selects_one_clip_and_enables_smoke_reporting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifests").mkdir()
            for split in ("holdout", "tuning"):
                (root / "manifests" / f"{split}.json").touch()
            weights, media = root / "coco.onnx", root / "clip.avi"
            weights.touch()
            media.touch()
            first = {"clip_id": "a", "path": str(media), "expected_sha256": None}
            second = {"clip_id": "b", "path": str(root / "never-opened.avi"), "expected_sha256": None}
            options = ["--dataset", directory, "--weights", str(weights), "--dry-run",
                       "--max-clips", "1", "--max-frames", "30"]
            with (
                patch("scripts.benchmark_windows.read_holdout", return_value=[first, second]),
                patch("scripts.benchmark_windows._run_trial", return_value={"status": "ok"}) as replay,
                patch("scripts.benchmark_windows.write_reports") as reports,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(options), 0)
            self.assertEqual(len(replay.call_args_list), 3)
            self.assertEqual({call.args[0]["clip_id"] for call in replay.call_args_list}, {"a"})
            self.assertEqual({call.args[1]["max_frames"] for call in replay.call_args_list}, {30})
            self.assertEqual({call.args[1]["max_aux_scans_per_hour"] for call in replay.call_args_list}, {0})
            self.assertEqual(reports.call_args.args[1]["run_mode"], "smoke")

    def test_cpu_and_rss_fallback_with_no_psutil(self):
        with patch("scripts.windows_benchmark_resources._psutil", return_value=None), patch(
            "scripts.windows_benchmark_resources.native_memory", return_value=20_000_000
        ):
            samples = ProcessSamples(0.002, None, self.fail)
            samples.start()
            try:
                samples.begin_replay()
                sleep(0.008)
                timing = samples.finish_replay()
                self.assertGreater(timing["replay_wall_seconds"], 0)
                self.assertGreaterEqual(timing["peak_process_cpu_pct"], 0)
                self.assertEqual(samples.finish(), 20)
            finally:
                samples.close()

    def test_coincident_cpu_samples_report_unavailable_peak(self):
        with patch("scripts.windows_benchmark_resources._psutil", return_value=None):
            samples = ProcessSamples(0.002, None, self.fail)
        with patch.object(samples, "_counters", side_effect=[(10.0, None, 0.2), (10.0, None, 0.3)]):
            samples.begin_replay()
            timing = samples.finish_replay()
        self.assertEqual(timing["replay_wall_seconds"], 0)
        self.assertIsNone(timing["peak_process_cpu_pct"])

    def test_weighted_summary_uses_separate_latency_clocks_and_reports_failed_rows(self):
        common = {"camera_site_id": "site", "lighting_mode": "ir", "schedule": "selective_recheck",
                  "status": "ok", "camera_seconds": 4, "peak_rss_mb": 60, "peak_process_cpu_pct": 62,
                  "accuracy": None, "decoded_frames": 48, "selected_frames": 12, "analyzed_frames": 9,
                  "dropped_frames": 3, "skipped_by_sampling": 36, "aux_scans_used": 1, "exit_alert_count": 0,
                  "latency_histograms_ms": {name: Counter({str(i): 9}) for i, name in enumerate(LATENCIES, 1)}}
        first = {**common, "clip_id": "=sample", "process_cpu_seconds": 1, "replay_wall_seconds": 4,
                 "input_resolution": [1280, 720], "video_codec": "avc1"}
        second = {**common, "clip_id": "b", "process_cpu_seconds": 3, "replay_wall_seconds": 12}
        totals = _summarize([first, second])
        self.assertEqual(totals["mean_process_cpu_pct"], 25)
        untimed = {**first, "replay_wall_seconds": 0, "peak_process_cpu_pct": None}
        self.assertEqual(_summarize([first, untimed])["mean_process_cpu_pct"], 25)
        self.assertEqual(totals["dropped_frame_rate_pct"], 25)
        self.assertEqual(totals["normal_speed_replay_latency_p95_ms"], 1)
        self.assertEqual(totals["simulated_live_capture_delay_p95_ms"], 2)
        self.assertIsNone(totals["missed_exits"])
        with TemporaryDirectory() as directory:
            failed = {"schedule": "selective_recheck", "camera_site_id": "site", "lighting_mode": "day",
                      "clip_id": "c", "status": "memory_guard"}
            metadata = {"host": {"logical_core_count": 8}, "run_mode": "smoke",
                        "settings": {"ort_intra_op_threads": 1, "target_sampling_fps": 3}}
            write_reports(Path(directory), metadata, [first, second, failed])
            result = json.loads((Path(directory) / "results_windows.json").read_text())
            self.assertEqual(sum(row["completed_trials"] == 0 for row in result["summary"]), 1)
            self.assertEqual(result["trials"][0]["clip_id"], "=sample")
            with (Path(directory) / "summary_windows.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["clip_id"], "'=sample")
            self.assertEqual(rows[0]["input_resolution"], "1280x720")
            self.assertEqual(rows[0]["video_codec"], "avc1")
            self.assertEqual(rows[0]["ort_intra_op_threads"], "1")
            self.assertEqual(rows[0]["logical_core_count"], "8")
            self.assertEqual(rows[0]["run_mode"], "smoke")
            self.assertTrue(any(row["status"] == "memory_guard" for row in rows))

    def test_summary_pools_event_delays_and_uses_only_verified_negative_exposure(self):
        common = {"status": "ok", "camera_seconds": 30, "peak_rss_mb": 60, "peak_process_cpu_pct": 62,
                  "process_cpu_seconds": 1, "replay_wall_seconds": 30,
                  "decoded_frames": 90, "selected_frames": 90, "analyzed_frames": 90,
                  "dropped_frames": 0, "skipped_by_sampling": 0, "aux_scans_used": 1, "exit_alert_count": 2,
                  "latency_histograms_ms": {name: Counter({1: 90}) for name in LATENCIES}}
        accuracy = {"matched_exits": 2, "missed_exits": 0, "false_alerts": 0, "fence_id_switches": 0,
                    "matched_exit_delays_ms": [100, 300]}
        first = {**common, "accuracy": accuracy, "negative_camera_seconds": 12, "negative_alerts": 0}
        second = {**common, "accuracy": {**accuracy, "matched_exit_delays_ms": [200, 600]}}
        result = _summarize([first, second])
        self.assertEqual(result["negative_camera_seconds"], 12)
        self.assertEqual(result["negative_alerts"], 0)
        self.assertIsNotNone(result["negative_alerts_95pct_upper_per_camera_hour"])
        self.assertEqual(result["matched_exit_delay_median_ms"], 250)
        self.assertEqual(result["matched_exit_delay_p95_ms"], 600)
        self.assertEqual(result["normal_speed_replay_latency_p95_ms"], 1)
