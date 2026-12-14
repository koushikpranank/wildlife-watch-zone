import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.animal_tracks import AnimalTracker
from src.boundary import Boundary
from src.classes import LIVESTOCK, UNKNOWN, WILD
from src.config import load_config
from src.explain import occlusion_probe
from src.pipeline import process_image, process_video


def detection(box, group=LIVESTOCK, label="cow", score=0.9):
    return {"box": box, "cls": group, "raw_label": label, "confidence": score}


class ExplainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = load_config()
        self.cfg["logging"]["event_log"] = str(self.root / "activity.csv")
        self.frame = np.full((180, 240, 3), 170, dtype=np.uint8)
        self.frame[:, :100] = 40
        self.image = self.root / "field.png"
        self.assertTrue(cv2.imwrite(str(self.image), self.frame))

    def test_photo_trace_separates_scores_geometry_and_label_mapping(self):
        class Detector:
            def detect(self, frame):
                return [detection((20, 20, 60, 80)), detection((20, 20, 60, 80), UNKNOWN, "dog"),
                        detection((145, 25, 175, 70), WILD, "zebra"),
                        detection((60, 20, 80, 60), WILD, "zebra", 0.5)]

        self.cfg["watch_zone"]["right"] = 0.5
        result = process_image(self.image, self.cfg, self.root, detector=Detector())
        trace = json.loads(Path(result["explanation_path"]).read_text())
        self.assertEqual(trace["status"], "LIVESTOCK")
        self.assertEqual(trace["groups"][LIVESTOCK],
                         {"votes": 1, "required": 1, "present_now": True, "confirmed": True})
        self.assertEqual([row["supports_zone_rule"] for row in trace["detections"]], [True, False, False, False])
        self.assertFalse(trace["detections"][2]["in_zone"])
        self.assertEqual(trace["detections"][0]["zone_anchor_px"], [40, 80])
        self.assertTrue(Path(result["annotated_path"]).is_file())

    def test_detail_detection_is_remapped_and_retains_its_pass(self):
        class Detector:
            def detect(self, frame, *, image_size=None):
                return [detection((4, 5, 24, 27))] if image_size == 512 else []

        result = process_image(self.image, self.cfg, self.root, detector=Detector(), detail=True)
        trace = result["explanation"]
        self.assertEqual(len(trace["analysis"]["passes"]), 7)
        self.assertEqual(len(trace["detections"]), 6)
        tile = trace["analysis"]["passes"][2]["region_px"]
        self.assertEqual(trace["detections"][1]["box_px"], (tile[0] + 4, tile[1] + 5, tile[0] + 24, tile[1] + 27))
        self.assertEqual(trace["detections"][1]["pass"], "detail_crop")

    def test_sensitivity_uses_same_crop_and_reports_no_match(self):
        class Detector:
            def detect(self, frame, *, image_size=None):
                calls.append((frame.shape, image_size))
                return [] if len(calls) == 1 else [detection((10, 10, 40, 50), score=0.7)]

        calls = []
        target = {**detection((30, 30, 60, 70)), "pass": "detail_crop",
                  "pass_region": (20, 20, 140, 120), "pass_input_size": 512}
        before = self.frame.copy()
        trace, overlay = occlusion_probe(self.frame, Detector(), target)
        self.assertEqual(calls, [((100, 120, 3), 512)] * 9)
        self.assertIsNone(trace["cells"][0]["matched_score"])
        self.assertEqual(trace["cells"][0]["region_px"], [30, 30, 40, 43])
        self.assertAlmostEqual(trace["cells"][1]["score_drop"], 0.2)
        np.testing.assert_equal(self.frame, before)
        self.assertFalse(np.array_equal(self.frame, overlay))

    def test_recording_writes_sample_timeline_and_strict_fence_evidence(self):
        class SequenceDetector:
            def __init__(self):
                self.positions = iter([78, 95, 98, 135, 155, 168])

            def detect(self, frame):
                x = next(self.positions)
                return [detection((x - 38, 20, x + 38, 110))]

        video = self.root / "crossing.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (240, 180))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(6):
                writer.write(self.frame)
        finally:
            writer.release()
        self.cfg["live"].update(boundary_mode="polygon",
                                boundary_points=[(.10, .10), (.5, .10), (.5, .95), (.10, .95)])
        result = process_video(video, self.cfg, self.root, detector=SequenceDetector(), retain_rows=False)
        self.assertEqual(result["frames_processed"], 6)
        self.assertEqual(result["events"], [])
        frames = [json.loads(line) for line in Path(result["explanation_path"]).read_text().splitlines()]
        self.assertEqual([frame["source_seconds"] for frame in frames], [0, .2, .4, .6, .8, 1.0])
        self.assertEqual(len(result["fence_events"]), 1)
        exit_event = frames[4]["fence_events"][0]
        self.assertEqual(exit_event["evidence"]["rule"], "strict_exit")
        self.assertEqual(exit_event["evidence"]["outside_samples"], 2)
        self.assertEqual(exit_event["evidence"]["arming_observation"]["samples"], 2)
        self.assertTrue(Path(result["annotated_path"]).is_file())

    def test_adaptive_exit_explains_the_decisive_outside_path(self):
        tracker = AnimalTracker(Boundary.from_percent_text("0,62\n100,62\n100,100\n0,100"),
                                groups=[LIVESTOCK], confidence=0.6, arming="adaptive")
        for i, bottom in enumerate([448, 450, 402]):
            _, exits = tracker.update([detection((150, 5, 490, bottom))], (720, 1280, 3), i / 3)
        self.assertEqual(len(exits), 1)
        trace = exits[0]["fence_trace"]
        self.assertEqual(trace["rule"], "adaptive_decisive")
        self.assertEqual(trace["last_inside_score"], 0.9)
        self.assertGreaterEqual(trace["last_box_iou"], trace["required_iou"])
        self.assertGreater(abs(trace["signed_distance_px"]), trace["outside_depth_limit_px"])
