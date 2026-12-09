"""Detection module - YOLOv8 wrapper.

The detector returns a list of dictionaries:
    {"box": (x1, y1, x2, y2), "raw_label": "cow", "cls": "livestock",
     "confidence": 0.87}

A COCO-pretrained YOLOv8 already knows person, cow, sheep, horse, dog,
elephant, bear, zebra and giraffe, so the system runs before any training.
Replace detector.weights in config.yaml with your fine-tuned model to add
Indian species such as wild boar and nilgai.
"""
from __future__ import annotations

from .classes import map_detection


class Detector:
    def __init__(self, cfg, *, image_size=None):
        d = cfg["detector"]
        self.class_map = cfg["class_map"]
        self.conf = d["confidence"]
        self.iou = d["iou"]
        self.imgsz = d["image_size"] if image_size is None else image_size
        self.device = d.get("device", "cpu")
        self.weights = d["weights"]
        self._model = None

    @property
    def model(self):
        """Loaded on first use so the rest of the project imports without torch."""
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.weights)
        return self._model

    def detect(self, frame, *, image_size=None):
        """Run the detector on one BGR frame (numpy array)."""
        results = self.model.predict(frame, imgsz=self.imgsz if image_size is None else image_size, conf=self.conf,
                                     iou=self.iou, device=self.device, verbose=False)
        names = results[0].names
        out = []
        for b in results[0].boxes:
            raw = names[int(b.cls[0])]
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            out.append({
                "box": (x1, y1, x2, y2),
                "raw_label": raw,
                "cls": map_detection(raw, self.class_map),
                "confidence": float(b.conf[0]),
            })
        return out


def build_detector(cfg, *, image_size=None):
    if cfg["detector"]["weights"].lower().endswith(".onnx"):
        from .onnx_detector import OnnxDetector
        return OnnxDetector(cfg, image_size=image_size)
    if threads := cfg["detector"].get("threads"):
        import torch
        torch.set_num_threads(threads)
    return Detector(cfg, image_size=image_size)
