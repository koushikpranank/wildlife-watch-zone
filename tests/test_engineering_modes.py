"""Check optional worker features without cameras or network services."""

import csv
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.run_feeds import load_feeds
from scripts.soak_test import alarm_rates
from src.alert_hook import AlertHook
from src.config import apply_model_profile, load_config
from src.live_capture import LatestFrameCapture, VideoSource
from src.live_detector import CameraQuality, ZoneDetector, detail_windows, measure_quality
from src.zone import WatchZone
from test_live import FakeCapture


class EngineeringModeTests(unittest.TestCase):
    def test_track_crop_needs_a_region_and_respects_rate_limit(self):
        detector = Mock()
        detector.detect.return_value = []
        settings = {"crop_mode": "track", "crop_size": 416, "max_crop_fps": 1}
        scanner = ZoneDetector(detector, WatchZone(), settings, 3)
        frame = np.random.default_rng(42).integers(0, 256, (120, 160, 3), dtype=np.uint8)
        with patch("src.live_detector.monotonic", return_value=10):
            scanner.detect(frame)
            self.assertEqual(scanner.crop_count, 0)
            scanner.request_track_uncertainty(None, (60, 50, 76, 69))
            scanner.detect(frame)
            scanner.detect(frame)
        self.assertEqual(scanner.crop_count, 1)
        self.assertEqual(scanner.analysis["detail"], "rate_limit")

    def test_camera_change_warning_requires_persistent_shift(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        shifted = np.roll(frame, 9, axis=1)
        zone, camera = WatchZone(), CameraQuality()
        camera.update(frame, zone, measure_quality(frame, zone), 1)
        for tick in (2, 3):
            result = camera.update(shifted, zone, measure_quality(shifted, zone), tick)
            self.assertNotIn("camera_position_changed", result.warnings)
        result = camera.update(shifted, zone, measure_quality(shifted, zone), 4)
        self.assertIn("camera_position_changed", result.warnings)

    def test_infrared_review_can_find_an_animal_in_bright_monochrome(self):
        frame = np.full((120, 160, 3), 120, dtype=np.uint8)
        animal = {"box": (30, 20, 80, 90), "raw_label": "animal", "cls": "unknown", "confidence": 0.9}
        for mode, expected in (("off", 0), ("auto", 0), ("infrared", 1)):
            with self.subTest(mode=mode):
                empty = type("Empty", (), {"detect": lambda self, image: []})()
                review = type("Review", (), {"detect": lambda self, image: [animal]})()
                detector = ZoneDetector(empty, WatchZone(), {"crop_mode": "off", "crop_size": 416,
                                        "night_review_mode": mode}, 5, review_detector=review)
                self.assertEqual(detector.detect(frame), [])
                self.assertEqual(detector.review_passes, expected)
                self.assertEqual(detector.review_candidates, [animal] if expected else [])
                detector.detect(frame)
                self.assertEqual(detector.review_passes, expected)

    def test_multiscale_has_a_wide_pass_and_overlapping_tiles(self):
        windows = detail_windows((100, 60, 700, 460), (600, 900, 3), {
            "crop_size": 416, "detail_scan": "multiscale", "detail_grid": [2, 2],
            "detail_overlap": 0.25, "detail_crop_sizes": [384, 512],
        })
        self.assertEqual(windows[0], (100, 60, 700, 460, 384))
        self.assertEqual(len(windows), 5)
        self.assertGreater(windows[1][2], windows[2][0])
        self.assertGreater(windows[1][3], windows[3][1])
        self.assertTrue(all(tile[-1] == 512 for tile in windows[1:]))

    def test_named_model_loads_matching_labels_and_coco_can_be_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "deer.onnx"
            weights.touch()
            cfg = load_config()
            cfg["model_profiles"] = {"ranch": {"weights": str(weights), "class_map": {"wild_animal": ["deer"]}}}
            apply_model_profile(cfg, "ranch")
            self.assertEqual(cfg["detector"]["weights"], str(weights))
            self.assertEqual(cfg["class_map"]["wild_animal"], ["deer"])
            apply_model_profile(cfg, "COCO")
            self.assertNotIn("deer", cfg["class_map"]["wild_animal"])

    def test_alert_hook_queue_is_bounded_while_delivery_is_busy(self):
        entered, release = Event(), Event()
        hook = AlertHook({"command": ["handler"], "queue_size": 1}, ["ANIMAL EXIT"])
        payload = {"status": "ANIMAL EXIT", "event_id": "event-1"}

        def deliver(*args, **kwargs):
            self.assertEqual(json.loads(kwargs["input"]), payload)
            entered.set()
            release.wait(2)

        with patch("src.alert_hook.subprocess.run", side_effect=deliver) as run:
            hook.start()
            try:
                hook.submit(payload)
                self.assertTrue(entered.wait(1))
                hook.submit(payload)
                hook.submit(payload)
                self.assertEqual(hook.counters()["dropped"], 1)
            finally:
                release.set()
                hook.close()
            self.assertEqual(run.call_count, 2)
            self.assertEqual(hook.counters()["delivered"], 2)

    def test_webhook_posts_json_metadata(self):
        hook = AlertHook({"url": "https://example.invalid/alert"}, ["ANIMAL EXIT"])
        payload = {"status": "ANIMAL EXIT", "event_id": "event-1"}
        with patch("src.alert_hook.build_opener") as opener:
            connection = opener.return_value.open
            connection.return_value.__enter__.return_value.status = 202
            hook._deliver(payload)
        request = connection.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), payload)

    def test_playlist_keeps_capture_alive_across_clips_and_counts_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("empty.mp4", "mixed.mp4")]
            for path in paths:
                path.touch()
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            reader = LatestFrameCapture(VideoSource.playlist(paths), timeout_ms=100, reconnect_seconds=0.1,
                                        opener=lambda *_: FakeCapture([frame] * 2, fps=10))
            reader.start()
            try:
                _, last, count, _ = reader.wait_after(4, 2)
                self.assertGreaterEqual(count, 5)
                self.assertGreaterEqual(last.generation, 3)
                self.assertAlmostEqual(reader.playlist_exposure()[1], 0.2)
            finally:
                reader.stop()
                reader.thread.join(2)
            self.assertFalse(reader.thread.is_alive())

    def test_false_alarm_rate_requires_known_empty_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            alert = Path(directory) / "alerts.csv"
            with alert.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows([["status", "clip_index"], ["ANIMAL EXIT", 0], ["WILDLIFE", 1], ["DEGRADED VIEW", 0]])
            rates = alarm_rates({"alert_csv": str(alert), "playlist_exposure_seconds": {0: 600, 1: 300}}, 1)
            self.assertEqual(rates["false_alarms_per_empty_camera_hour"], 6)
            self.assertEqual(rates["mixed_alarms_unscored"], 1)
            self.assertIsNone(rates["negative_alerts_95pct_upper_per_camera_hour"])
            rates = alarm_rates({"alert_csv": str(alert), "playlist_exposure_seconds": {0: 600}}, 0)
            self.assertIsNone(rates["negative_alerts"])
            self.assertIsNone(rates["negative_alerts_95pct_upper_per_camera_hour"])
            alert.write_text("status,clip_index\nDEGRADED VIEW,0\n", encoding="utf-8")
            rates = alarm_rates({"alert_csv": str(alert), "playlist_exposure_seconds": {0: 600}}, 1)
            self.assertEqual(rates["negative_alerts"], 0)
            self.assertAlmostEqual(rates["negative_alerts_95pct_upper_per_camera_hour"], 17.97439364)

    def test_feed_list_resolves_replays_relative_to_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "recording.mp4").touch()
            path = directory / "feeds.yaml"
            path.write_text("feeds:\n  - name: pasture\n    replay: recording.mp4\n  - name: yard\n    webcam: 0\n")
            self.assertEqual([(name, source.kind) for name, source, _ in load_feeds(path)],
                             [("pasture", "replay"), ("yard", "webcam")])
