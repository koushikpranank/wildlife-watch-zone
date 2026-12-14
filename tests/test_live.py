"""Verify pacing, camera reconnects, evidence and crop geometry without a camera."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import Mock

import numpy as np

from src.config import load_config
from src.live import EXIT, PERSON_EXIT, PERSON_IN_FENCE, LiveSession, validate_alert_rules
from src.live_capture import LatestFrameCapture, VideoSource
from src.live_detector import ZoneDetector, merge_detections
from src.live_profiles import apply_preset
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

    def read(self, destination=None):
        frame = next(self.frames, None)
        if frame is not None and destination is not None and destination.shape == frame.shape:
            np.copyto(destination, frame)
            return True, destination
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
    def test_low_power_limits_file_decoders_and_keeps_the_live_decoder_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            path.touch()
            cfg = load_config()
            cfg["logging"]["out_dir"] = folder
            apply_preset(cfg, "Low power")
            replay = LiveSession(VideoSource.replay(path), cfg)
            playlist = LiveSession(VideoSource.playlist([path]), cfg)
            camera = LiveSession(VideoSource.rtsp("rtsp://example.invalid/stream"), cfg)
            self.assertEqual(replay.reader.opener.keywords["decoder_threads"], 1)
            self.assertEqual(playlist.reader.opener.keywords["decoder_threads"], 1)
            self.assertEqual(camera.reader.opener.keywords["decoder_threads"], 2)
            apply_preset(cfg, "Balanced")
            self.assertEqual(LiveSession(VideoSource.replay(path), cfg).reader.opener.keywords["decoder_threads"], 2)

    def test_person_can_be_confirmed_and_exit_with_feet_outside_the_fence(self):
        class PersonDetector(FakeDetector):
            def detect(self, frame, *, image_size=None):
                x = int(frame[0, 0, 0])
                return [{"box": (x - 11, 28, x + 11, 97), "raw_label": "person",
                         "cls": "human", "confidence": 0.9}] if x else []

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "person-crossing.mp4"
            path.touch()
            cfg = load_config()
            cfg["logging"]["out_dir"] = folder
            cfg["live"].update(crop_mode="off", sample_fps=10, boundary_mode="polygon",
                               boundary_groups=["human"], person_boundary_anchor="center",
                               boundary_points=[(.10, .30), (.55, .30), (.55, .80), (.10, .80)],
                               alert_statuses=[PERSON_IN_FENCE, PERSON_EXIT, EXIT])
            frames = []
            for x in (35, 41, 47, 54, 59, 65, 70):
                frame = np.full((100, 100, 3), 170, dtype=np.uint8)
                frame[:, :50] = 70
                frame[0, 0] = x
                frames.append(frame)
            session = LiveSession(VideoSource.replay(path), cfg, opener=lambda *_: FakeCapture(frames, fps=5),
                                  detector_factory=PersonDetector)
            session.start()
            session.thread.join(5)
            snapshot = session.snapshot()
            self.assertEqual(snapshot["state"], "ENDED")
            self.assertEqual(snapshot["alert_count"], 2)
            with (session.output / "alerts.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([(row["status"], row["track_id"]) for row in rows],
                             [(PERSON_IN_FENCE, "1"), (PERSON_EXIT, "1")])
            self.assertTrue(all(Path(row["evidence"]).is_file() for row in rows))
            self.assertTrue(Path(rows[0]["entry_evidence"]).is_file())
            self.assertTrue(Path(rows[1]["entry_evidence"]).is_file())
            self.assertTrue(Path(rows[1]["exit_evidence"]).is_file())
            entry_trace = json.loads((session.output / f"{rows[1]['event_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(entry_trace["entry_evidence"]["track_id"], 1)
            self.assertEqual(entry_trace["exit_evidence"]["track_id"], 1)
            self.assertTrue((session.output / entry_trace["entry_evidence"]["image"]).is_file())
            self.assertTrue((session.output / entry_trace["exit_evidence"]["image"]).is_file())
            self.assertLess(entry_trace["entry_evidence"]["source_seconds"],
                            entry_trace["exit_evidence"]["source_seconds"])

    def test_webcam_first_frame_is_available_during_model_startup(self):
        began, warmed = Event(), Event()

        def build(cfg, *, image_size):
            began.set()
            if not warmed.wait(3):
                raise RuntimeError("The test did not release model startup")
            return FakeDetector(cfg, image_size=image_size)

        cfg = load_config()
        cfg["live"].update(alert_statuses=[], timeout_ms=250, reconnect_seconds=0.07)
        capture = FakeCapture([None, np.full((48, 64, 3), 130, dtype=np.uint8)])
        session = LiveSession(VideoSource.webcam(0), cfg, opener=lambda *_: capture, detector_factory=build)
        session.start()
        try:
            self.assertTrue(began.wait(2))
            starting = session.snapshot()
            self.assertEqual(starting["captured"], 1)
            self.assertEqual(starting["analyzed"], 0)
            self.assertTrue(starting["startup_preview"].startswith(b"\xff\xd8"))
        finally:
            warmed.set()
            session.stop()
            session.thread.join(4)
        self.assertTrue(capture.released)
        self.assertEqual(session.snapshot()["state"], "STOPPED")

    def test_webcam_with_no_frames_reports_camera_error_before_model_start(self):
        cfg = load_config()
        cfg["live"].update(timeout_ms=80, reconnect_seconds=0.04)
        detector_factory = Mock()
        capture = FakeCapture([])
        session = LiveSession(VideoSource.webcam(0), cfg, opener=lambda *_: capture,
                              detector_factory=detector_factory)
        session.start()
        self.addCleanup(session.stop)
        session.thread.join(3)
        self.assertEqual(session.snapshot()["state"], "ERROR")
        self.assertEqual(session.snapshot()["error"], "webcam_no_frame")
        detector_factory.assert_not_called()

    def test_alert_names_are_normalized_and_exit_is_supported(self):
        settings = {"cooldown_seconds": 10, "alert_statuses": [" animal  exit ", EXIT, "wildlife"]}
        self.assertEqual(validate_alert_rules(settings), [EXIT, "WILDLIFE"])

    def test_invalid_alert_settings_identify_the_field(self):
        with self.assertRaisesRegex(ValueError, "live.cooldown_seconds"):
            validate_alert_rules({"cooldown_seconds": -1, "alert_statuses": [EXIT]})
        with self.assertRaisesRegex(ValueError, "live.alert_statuses"):
            validate_alert_rules({"cooldown_seconds": 10, "alert_statuses": "WILDLIFE"})
        with self.assertRaisesRegex(ValueError, "UNKNOWN EVENT"):
            validate_alert_rules({"cooldown_seconds": 10, "alert_statuses": ["unknown event"]})

    def test_replay_saves_the_observed_exit_and_track_id(self):
        self._check_replay_exit()

    def test_headless_replay_keeps_exit_proof_without_rendering_previews(self):
        self._check_replay_exit(render_preview=False)

    def _check_replay_exit(self, **session_options):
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
                                  detector_factory=TokenDetector, **session_options)
            session.start()
            session.thread.join(5)
            snapshot = session.snapshot()
            self.assertEqual(snapshot["state"], "ENDED")
            if session_options.get("render_preview", True):
                self.assertTrue(snapshot["boundary_guide"])
                self.assertTrue(snapshot["last_result"]["jpeg"])
            else:
                self.assertIsNone(snapshot["boundary_guide"])
                self.assertIsNone(snapshot["last_result"]["jpeg"])
            self.assertEqual(snapshot["alert_count"], 1)
            alert = snapshot["alerts"][0]
            self.assertEqual((alert["status"], alert["track_id"]), (EXIT, 1))
            self.assertEqual(float(alert["source_seconds"]), 1.0)
            self.assertTrue(Path(alert["evidence"]).is_file())
            self.assertTrue((session.output / "track-00001-entry.jpg").is_file())
            explanation = json.loads((session.output / (alert["event_id"] + ".json")).read_text())
            self.assertEqual(explanation["event_id"], alert["event_id"])
            self.assertEqual(explanation["track_id"], 1)
            self.assertEqual(explanation["rule"], "strict_exit")
            self.assertEqual(explanation["fence"]["outside_samples"], 2)
            self.assertEqual(explanation["sample"]["model"], Path(cfg["detector"]["weights"]).name)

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

    def test_headless_replay_reuses_capture_buffers_without_mutating_selected_frames(self):
        frame_values = [10, 30, 50, 70]
        images = [np.full((8, 8, 3), value, dtype=np.uint8) for value in frame_values]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "recording.mp4"
            path.touch()
            reader = LatestFrameCapture(VideoSource.replay(path), timeout_ms=500,
                                        reconnect_seconds=.1, reuse_replay_buffers=True,
                                        opener=lambda *_: FakeCapture(images, fps=10))
            reader.start()
            try:
                _, first, _, _ = reader.wait_after(0, 1)
                _, last, count, _ = reader.wait_after(3, 1)
                self.assertEqual(count, 4)
                self.assertEqual(int(first.image[0, 0, 0]), frame_values[0])
                self.assertEqual(int(last.image[0, 0, 0]), frame_values[-1])
                self.assertIsNone(reader.snapshot()[1].image)
            finally:
                reader.stop()
                reader.thread.join(1)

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

    def test_detail_crop_can_use_primary_detector_only(self):
        cfg = load_config()
        cfg["live"].update(crop_mode="fixed", crop_size=32)
        full = FakeDetector(cfg, image_size=64)
        crop = FakeDetector(cfg, image_size=64)
        detector = ZoneDetector(full, WatchZone(left=.5, bottom=.6), cfg["live"], 5,
                                crop_detector=crop)
        detector.detect(np.full((100, 100, 3), 150, dtype=np.uint8))
        self.assertEqual((full.calls, crop.calls), (1, 1))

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
