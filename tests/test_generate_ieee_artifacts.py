"""Regression tests for measured IEEE tables and unavailable data."""

import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.generate_ieee_artifacts import NA, hardware_table, main, operating_table, tracker_table
from scripts.ieee_evidence import ReplayEvidence, operating_point, sha256, tracker_points


def trial(clip, *, seconds=3600, negative=False, alerts=0, lighting="ir"):
    return {
        "clip_id": clip, "camera_site_id": "site", "schedule": "coco_only", "lighting_mode": lighting,
        "status": "ok", "camera_seconds": seconds, "exit_alert_count": alerts,
        "decoded_frames": 60, "expected_frame_count": 60, "aux_scans_used": 0,
        "accuracy": {"matched_exits": int(not negative), "missed_exits": 0, "false_alerts": alerts},
    }


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class GenerateIeeeArtifactsTests(unittest.TestCase):
    def test_poisson_bound_requires_verified_positive_exposure_and_zero_negative_alerts(self):
        negative = trial("negative", negative=True)
        positive = trial("positive", seconds=3600, alerts=1)
        report = {"run_mode": "benchmark", "status": "complete", "trials": [negative, positive]}
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            report_path = folder / "results.json"
            manifest = folder / "holdout.json"
            records = [
                {"id": "negative", "camera_site_id": "site", "events": [{"is_negative_only": True}]},
                {"id": "positive", "camera_site_id": "site", "events": [{"is_negative_only": False}]},
            ]
            write_json(manifest, {"sessions": records})
            write_json(report_path, {**report, "manifest": str(manifest), "manifest_sha256": sha256(manifest)})
            evidence = ReplayEvidence.read(report_path)
            result = operating_point(evidence, evidence.rows())
            self.assertEqual(result["scored_hours"], 2)
            self.assertEqual(result["false_rate"], 0.5)
            self.assertEqual(result["negative_hours"], 1)
            self.assertAlmostEqual(result["upper"], -log(0.05))
            self.assertIn("ir & coco\\_only & 0 & 2/2", operating_table(evidence))
            self.assertIn("1.000000 & 0 & 3.00", operating_table(evidence))
            mixed = operating_point(evidence, [positive])
            self.assertIsNone(mixed["upper"])
            self.assertIsNone(mixed["negative_hours"])
            negative["exit_alert_count"] = 1
            self.assertIsNone(operating_point(evidence, [negative])["upper"])
            self.assertEqual(operating_point(evidence, [negative])["negative_alerts"], 1)

    def test_smoke_and_linux_reports_cannot_be_published_as_windows_telemetry(self):
        row = {**trial("first"), "process_cpu_seconds": 1, "replay_wall_seconds": 2,
               "peak_process_cpu_pct": 75, "peak_rss_mb": 150, "selected_frames": 10, "dropped_frames": 1,
               "latency_histograms_ms": {"normal_speed_replay_latency": {"15": 2, "47": 1}}}
        report = {"run_mode": "benchmark", "status": "complete", "trials": [row]}
        for mode, host, available in (
            ("benchmark", "Linux-arm", False), ("smoke", "Windows-11", False),
            ("benchmark", "Windows-11", True),
        ):
            source = ReplayEvidence(Path("report.json"), {**report, "run_mode": mode, "host": {"os": host}}, {}, {})
            table = hardware_table(source)
            self.assertEqual("50.00 & 75.00 & 150.00 & 10.00 & 15/47" in table, available)

    def test_trackers_require_identical_cached_inputs(self):
        def model(mode, cache):
            return {"tracker": mode, "sessions": [{"session": "clip", "detection_cache": cache}],
                    "metrics": {"matched_exits": 1, "missed_exits": 1, "fence_id_switches": 2}}
        report = {"models": {"first": model("current", "a"), "second": model("iou_only", "a")}}
        points, caches = tracker_points(report)
        table = tracker_table(points, caches)
        self.assertIn("current & 2 & 1/2 & 50.0", table)
        self.assertIn(f"bytetrack & {NA}", table)
        report["models"]["second"] = model("iou_only", "b")
        with self.assertRaisesRegex(ValueError, "identical sessions and detection caches"):
            tracker_points(report)

    def test_cli_writes_all_four_files_and_leaves_missing_scores_blank(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = root / "crossings.md"
            study.write_text("## Scoring\n\n```bash\npython scripts/evaluate_crossings.py MEDIA\n```\n")
            report = root / "results.json"
            write_json(report, {"trials": [], "status": "complete", "run_mode": "smoke", "command_args": ["--dry-run"]})
            out = root / "out"
            self.assertEqual(main(["--results", str(report), "--study", str(study), "--output-root", str(out)]), 0)
            paths = {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()}
            self.assertEqual(paths, {"paper/tables/operating_points.tex", "paper/tables/tracker_ablation.tex",
                                     "paper/tables/hardware_telemetry.tex", "REPRODUCIBILITY.md"})
            provenance = (out / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
            self.assertIn("python scripts/benchmark_windows.py --dry-run", provenance)
            self.assertIn("python scripts/evaluate_crossings.py MEDIA", provenance)
