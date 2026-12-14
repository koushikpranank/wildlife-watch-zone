"""CPU-only inference for dynamic Ultralytics YOLO detection exports."""

import ast
import math

import cv2
import numpy as np

from .classes import map_detection
from .config import resolve


class OnnxDetector:
    def __init__(self, cfg, *, image_size=None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg["detector"].get("threads", 2)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        weights = resolve(cfg, cfg["detector"]["weights"])
        try:
            self.session = ort.InferenceSession(str(weights), sess_options=options,
                                                providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise OSError(f"ONNX Runtime could not load {weights.name}.") from exc
        inputs = self.session.get_inputs()
        metadata = self.session.get_modelmeta().custom_metadata_map
        if (len(inputs) != 1 or len(inputs[0].shape) != 4
                or all(isinstance(size, int) for size in inputs[0].shape[2:])
                or metadata.get("task") != "detect"):
            raise ValueError("Use a dynamic Ultralytics YOLOv8 or YOLO11 detection ONNX export with nms=False.")
        self.input_name = inputs[0].name
        try:
            self.names = ast.literal_eval(metadata.get("names", "{}"))
        except (ValueError, SyntaxError) as exc:
            raise ValueError("Invalid class names in the ONNX export.") from exc
        if not isinstance(self.names, dict) or not self.names:
            raise ValueError("The ONNX export must include its class names.")
        self.stride = int(metadata.get("stride", 32))
        self.end_to_end = metadata.get("end2end", "").lower() == "true"
        self.settings = cfg["detector"]
        self.image_size = image_size or self.settings["image_size"]
        self.class_map = cfg["class_map"]

    def detect(self, frame, *, image_size=None):
        height, width = frame.shape[:2]
        size = image_size or self.image_size
        size = math.ceil(size / self.stride) * self.stride
        ratio = size / max(height, width)
        scaled_width, scaled_height = max(1, round(width * ratio)), max(1, round(height * ratio))
        pad_x, pad_y = (-scaled_width) % self.stride, (-scaled_height) % self.stride
        if self.end_to_end and size >= 320:
            # Some end-to-end exports select 1,000 proposals even on narrow inputs.
            pad_x = max(pad_x, 160 - scaled_width)
            pad_y = max(pad_y, 160 - scaled_height)
        left, top = pad_x // 2, pad_y // 2
        resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_y - top, left, pad_x - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1 / 255, swapRB=True)
        output = self.session.run(None, {self.input_name: blob})[0]
        if self.end_to_end:
            return self._postprocessed(output, width, height, left, top, ratio)
        if output.ndim != 3 or output.shape[1] != 4 + len(self.names):
            raise ValueError("Expected raw YOLO boxes and class scores. Export with nms=False.")
        predictions = output[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(predictions)), classes + 4]
        keep = scores > self.settings["confidence"]
        scores, classes = scores[keep], classes[keep]
        boxes = predictions[keep, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        retained = []
        for category in np.unique(classes):
            indices = np.flatnonzero(classes == category)
            kept = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(),
                                   self.settings["confidence"], self.settings["iou"])
            retained.extend(int(indices[index]) for index in kept)
        ordered = sorted(retained, key=lambda index: scores[index], reverse=True)[:300]
        result = []
        for index in ordered:
            x, y, w, h = boxes[index]
            x1, x2 = np.clip((np.array([x, x + w]) - left) / ratio, 0, width)
            y1, y2 = np.clip((np.array([y, y + h]) - top) / ratio, 0, height)
            if int(x2) <= int(x1) or int(y2) <= int(y1):
                continue
            name = self.names[int(classes[index])]
            result.append({"box": (int(x1), int(y1), int(x2), int(y2)), "raw_label": name,
                           "cls": map_detection(name, self.class_map), "confidence": float(scores[index])})
        return result

    def _postprocessed(self, output, width, height, left, top, ratio):
        if output.ndim != 3 or output.shape[-1] != 6:
            raise ValueError("Expected end-to-end YOLO detections with six values per box.")
        result = []
        for row in output[0]:
            x1, y1, x2, y2, score, cls = row
            if score <= self.settings["confidence"] or int(cls) not in self.names:
                continue
            x = np.clip((np.array([x1, x2]) - left) / ratio, 0, width).astype(int)
            y = np.clip((np.array([y1, y2]) - top) / ratio, 0, height).astype(int)
            if x[1] > x[0] and y[1] > y[0]:
                name = self.names[int(cls)]
                result.append({"box": (int(x[0]), int(y[0]), int(x[1]), int(y[1])), "raw_label": name,
                               "cls": map_detection(name, self.class_map), "confidence": float(score)})
        return result[:300]
