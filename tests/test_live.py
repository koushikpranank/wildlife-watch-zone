"""Verify pacing, camera reconnects, evidence and crop geometry without a camera."""

import csv
import tempfile
import unittest
from pathlib import Path
from time import monotonic

import numpy as np

from src.config import load_config
from src.live import LiveSession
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


if __name__ == "__main__":
    unittest.main()
