"""Verify decoding of exported end-to-end boxes without loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.classes import WILD
from src.config import load_config
from src.onnx_detector import OnnxDetector


class OnnxDetectorTests(unittest.TestCase):
    def test_end_to_end_output_is_filtered_and_mapped_to_source_coordinates(self):
        cfg = load_config()
        cfg["class_map"] = {WILD: ["animal"]}
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="frame", shape=[1, 3, "height", "width"])]
        session.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map={
            "task": "detect", "end2end": "True", "names": "{0: 'animal'}",
        })
        session.run.return_value = [np.array([[
            [30, 32, 80, 72, .87, 0], [30, 48, 80, 90, .2, 0], [30, 48, 80, 90, .98, 3],
        ]], dtype=np.float32)]
        runtime = SimpleNamespace(SessionOptions=Mock(), InferenceSession=Mock(return_value=session))
        with patch.dict("sys.modules", {"onnxruntime": runtime}):
            model = OnnxDetector(cfg, image_size=320)
        frame = np.zeros((128, 320, 3), dtype=np.uint8)
        rows = model.detect(frame)
        padded = session.run.call_args.args[1]["frame"]
        self.assertEqual(padded.shape, (1, 3, 160, 320))
        self.assertEqual([(d["box"], d["raw_label"], d["cls"]) for d in rows],
                         [((30, 16, 80, 56), "animal", WILD)])
