"""Verify pacing, camera reconnects, evidence and crop geometry without a camera."""

import csv
import tempfile
import unittest
from pathlib import Path
from time import monotonic

import numpy as np

from src.config import load_config
from src.live import EXIT, LiveSession
from src.live_capture import LatestFrameCapture, VideoSource
from src.live_detector import ZoneDetector, merge_detections
from src.zone import WatchZone


class FakeCapture:
    def __init__(self, frames, fps=10):
        self.frames = iter(frames)
        self.fps = fps
        self.released = False

    def isOpened(self):
        return True

    def get(self, _prop):
        return self.fps

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, _cfg, *, image_size):
        self.calls = 0

    def detect(self, frame, *, image_size=None):
        self.calls += 1
        if not frame.any():
            return []
        return [{"box": (5, 5, 25, 28), "raw_label": "elephant",
                 "cls": "wild_animal", "confidence": 0.9}]


class LiveTests(unittest.TestCase):
    def test_replay_saves_the_observed_exit_and_track_id(self):
        class TokenDetector(FakeDetector):
            def detect(self, frame, *, image_size=None):
                x = int(frame[0, 0, 0])
                return [{"box": (x - 11, 38, x + 11, 75), "raw_label": "cow",
                         "cls": "livestock", "confidence": 0.9}] if x else []

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "crossing.mp4"
            path.touch()
            cfg = load_config()
            cfg["logging"]["out_dir"] = folder
            cfg["live"].update(crop_mode="off", sample_fps=10, alert_statuses=[EXIT], boundary_mode="polygon",
                               boundary_points=[(.10, .15), (.55, .15), (.55, .95), (.10, .95)],
                               boundary_edge_guide=True)
            frames = []
            for x in [35, 41, 47, 54, 59, 65, 70]:
                frame = np.full((100, 100, 3), 170, dtype=np.uint8)
                frame[:, :50] = 70
                frame[0, 0] = x
                frames.append(frame)
            session = LiveSession(VideoSource.replay(path), cfg, opener=lambda *_: FakeCapture(frames, fps=5),
                                  detector_factory=TokenDetector)
            session.start()
            session.thread.join(5)
            snapshot = session.snapshot()
            self.assertEqual(snapshot["state"], "ENDED")
            self.assertTrue(snapshot["boundary_guide"])
            self.assertEqual(snapshot["alert_count"], 1)
            alert = snapshot["alerts"][0]
            self.assertEqual((alert["status"], alert["track_id"]), (EXIT, 1))
            self.assertEqual(float(alert["source_seconds"]), 1.0)
            self.assertTrue(Path(alert["evidence"]).is_file())

    def test_replay_generates_one_local_alert_and_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "test.mp4").touch()
            cfg = load_config()
            cfg["logging"]["out_dir"] = str(path)
            cfg["decision"]["confirm_frames"] = 2
            cfg["live"]["alert_statuses"] = ["WILDLIFE"]
            frames = [np.full((48, 64, 3), 130, dtype=np.uint8) for _ in range(9)]
            capture = FakeCapture(frames)
            session = LiveSession(
                VideoSource.replay(path / "test.mp4"), cfg,
                opener=lambda *_: capture, detector_factory=FakeDetector,
            )
            started = monotonic()
            session.start()
            session.thread.join(5)
            self.assertFalse(session.running())
            self.assertTrue(capture.released)
            self.assertGreaterEqual(monotonic() - started, 0.7)
            snapshot = session.snapshot()
            self.assertEqual(snapshot["state"], "ENDED")
            self.assertGreaterEqual(snapshot["analyzed"], 3)
            self.assertEqual(snapshot["alert_count"], 1)
            with (session.output / "alerts.csv").open() as csv_file:
                alerts = list(csv.DictReader(csv_file))
            self.assertEqual(alerts[0]["status"], "WILDLIFE")
            self.assertGreaterEqual(float(alerts[0]["source_seconds"]), 0.1)
            self.assertGreater(Path(alerts[0]["evidence"]).stat().st_size, 0)

    def test_capture_reconnects_and_keeps_only_latest_frame(self):
        frame = np.zeros((12, 12, 3), dtype=np.uint8)
        first = FakeCapture([])
        second = FakeCapture([frame] * 80)
        attempts = iter((first, second))
        source = VideoSource.rtsp("rtsp://test:private@example.invalid:1234/stream")
        self.assertNotIn("private", repr(source))
        reader = LatestFrameCapture(source, timeout_ms=100, reconnect_seconds=0.02,
                                    opener=lambda *_: next(attempts, FakeCapture([])))
        try:
            reader.start()
            deadline = monotonic() + 1
            seen = False
            while monotonic() < deadline:
                _, _, sequence, failures = reader.wait_after(1000, 0.02)
                if sequence == 80 and failures >= 2:
                    seen = True
                    break
            self.assertTrue(seen)
            self.assertTrue(first.released and second.released)
        finally:
            reader.stop()
            reader.thread.join(1)
        self.assertFalse(reader.thread.is_alive())

    def test_crop_remaps_boxes_and_merges_duplicates(self):
        cfg = load_config()
        cfg["live"].update(crop_mode="fixed", crop_size=32)
        frame = np.full((100, 100, 3), 150, dtype=np.uint8)
        detector = ZoneDetector(FakeDetector(cfg, image_size=64),
                                WatchZone(left=0.5, top=0, right=1, bottom=0.6),
                                cfg["live"], 5)
        boxes = [record["box"] for record in detector.detect(frame)]
        self.assertIn((55, 5, 75, 28), boxes)
        self.assertEqual(detector.crop_count, 1)
        detector.detect(frame)
        self.assertEqual(detector.crop_count, 1)
        fake = {"box": (0, 0, 10, 10), "raw_label": "elephant", "confidence": 0.7}
        self.assertEqual(merge_detections([fake, {**fake, "confidence": 0.9}]), [
            {**fake, "confidence": 0.9},
        ])

    def test_detail_strip_keeps_the_full_frame_and_checks_alternate_tiles(self):
        cfg = load_config()
        cfg["live"].update(crop_mode="fixed", crop_size=32, detail_tiles=2)
        frame = np.full((100, 200, 3), 150, dtype=np.uint8)
        detector = ZoneDetector(FakeDetector(cfg, image_size=64), WatchZone(), cfg["live"], 5,
                                detail_zone=WatchZone(top=0.5, bottom=0.8))
        first = detector.detect(frame)
        detector.last_crop = float("-inf")
        second = detector.detect(frame)
        self.assertEqual({item["box"] for item in first}, {(5, 5, 25, 28), (5, 55, 25, 78)})
        self.assertEqual({item["box"] for item in second}, {(5, 5, 25, 28), (85, 55, 105, 78)})

    def test_night_review_candidates_do_not_reach_the_alert_path(self):
        class ReviewDetector:
            def detect(self, frame):
                return [{"box": (5, 5, 25, 28), "raw_label": "animal", "cls": "unknown", "confidence": 0.9}]

        cfg = load_config()
        cfg["live"].update(crop_mode="off")
        detector = ZoneDetector(FakeDetector(cfg, image_size=64), WatchZone(), cfg["live"], 5,
                                review_detector=ReviewDetector())
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])
        self.assertEqual(detector.review_candidates[0]["raw_label"], "animal")
        self.assertEqual(detector.detect(frame), [])
        self.assertEqual(detector.review_candidates, [])
        self.assertEqual(detector.review_passes, 1)


if __name__ == "__main__":
    unittest.main()
