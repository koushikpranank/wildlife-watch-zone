"""Select a bounded extra watch-zone pass on the CPU."""

from dataclasses import dataclass
from time import monotonic

import cv2

from .classes import UNKNOWN


def overlap(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = (first[2] - first[0]) * (first[3] - first[1])
    area += (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area - intersection) if intersection and area > intersection else 0.0


def merge_detections(detections):
    result = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if not any(item["raw_label"] == detection["raw_label"]
                   and overlap(item["box"], detection["box"]) >= 0.5 for item in result):
            result.append(detection)
    return result


@dataclass(frozen=True)
class FrameQuality:
    brightness: float
    contrast: float
    degraded: bool


class ZoneDetector:
    def __init__(self, detector, zone, settings, sampling_fps):
        self.detector = detector
        self.zone = zone
        self.settings = settings
        self.frame_budget = 0.85 / sampling_fps
        self.last_crop = float("-inf")
        self.crop_cost = None
        self.crop_count = 0
        self.quality = FrameQuality(0, 0, False)

    def detect(self, frame):
        height, width = frame.shape[:2]
        x1, y1 = int(width * self.zone.left), int(height * self.zone.top)
        x2, y2 = round(width * self.zone.right), round(height * self.zone.bottom)
        crop = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        preview = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        mean, contrast = cv2.meanStdDev(gray)
        brightness, spread = float(mean.item()), float(contrast.item())
        self.quality = FrameQuality(brightness, spread, spread < 5 or brightness < 10)

        start = monotonic()
        detections = self.detector.detect(frame)
        base_cost = monotonic() - start
        crop_size = self.settings["crop_size"]
        crop_extent = max(crop.shape[:2])
        since_crop = start - self.last_crop
        mode = self.settings["crop_mode"]
        if (mode == "off" or crop_extent < crop_size or crop_extent >= 0.83 * max(height, width)
                or since_crop < 1 / self.settings["max_crop_fps"]
                or base_cost + (self.crop_cost if self.crop_cost is not None else base_cost) > self.frame_budget):
            return detections

        if mode == "adaptive":
            candidate = any(
                item["cls"] != UNKNOWN and self.zone.contains(item["box"], frame.shape)
                and (item["confidence"] < 0.7
                     or (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])
                     < 0.015 * width * height)
                for item in detections
            )
            if not candidate and brightness >= 55 and since_crop < self.settings["probe_seconds"]:
                return detections
            if self.quality.degraded:
                return detections

        self.last_crop = start
        began = monotonic()
        extra = self.detector.detect(crop, image_size=crop_size)
        observed = monotonic() - began
        self.crop_cost = observed if self.crop_cost is None else 0.8 * self.crop_cost + 0.2 * observed
        self.crop_count += 1
        remapped = []
        for detection in extra:
            left, top, right, bottom = detection["box"]
            remapped.append({**detection, "box": (left + x1, top + y1, right + x1, bottom + y1)})
        return merge_detections(detections + remapped)
