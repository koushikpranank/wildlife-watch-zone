"""Select a bounded extra watch-zone pass on the CPU."""

from dataclasses import dataclass
from time import monotonic

import cv2

from .classes import LIVESTOCK, UNKNOWN, WILD

DETAIL_SCANS = {"legacy": "Single area or two tiles", "grid": "Overlapping grid", "multiscale": "Wide + overlapping grid"}


def _tile_intervals(low, high, count, overlap_fraction):
    span = (high - low) / (1 + (count - 1) * (1 - overlap_fraction))
    step = span * (1 - overlap_fraction)
    return [(round(low + n * step), round(low + n * step + span)) for n in range(count)]


def detail_windows(bounds, frame_shape, settings):
    """Return valid crop windows in round-robin order for a fixed-size source."""
    x1, y1, x2, y2 = bounds
    height, width = frame_shape[:2]
    rows, columns = settings.get("detail_grid", (2, 2))
    fraction = settings.get("detail_overlap", 0.25)
    scan = settings.get("detail_scan", "legacy")
    wide_size, tile_size = settings.get("detail_crop_sizes", (384, settings["crop_size"]))
    windows = [(*bounds, wide_size)] if scan == "multiscale" else []
    for top, bottom in _tile_intervals(y1, y2, rows, fraction):
        for left, right in _tile_intervals(x1, x2, columns, fraction):
            windows.append((left, top, right, bottom, tile_size))
    return [window for window in windows
            if (min(window[2] - window[0], window[3] - window[1]) >= 32
                and (window[2] - window[0]) * (window[3] - window[1]) < 0.72 * width * height)]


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
    def __init__(self, detector, zone, settings, sampling_fps, *, detail_zone=None, review_detector=None):
        self.detector = detector
        self.zone = zone
        self.settings = settings
        self.detail_zone = detail_zone
        self.review_detector = review_detector
        self.review_passes = 0
        self.last_review = float("-inf")
        self.review_cost = None
        self.review_candidates = []
        self.frame_budget = 0.85 / sampling_fps
        self.last_crop = float("-inf")
        self.crop_cost = None
        self.crop_count = 0
        self.window_shape = None
        self.windows = []
        self.quality = FrameQuality(0, 0, False)

    def _review_if_due(self, frame, detections, began, base_cost):
        self.review_candidates = []
        mode = self.settings.get("night_review_mode", "auto")
        if (self.review_detector is None
                or mode == "off"
                or (mode == "auto" and self.quality.brightness > self.settings.get("night_review_brightness", 100))
                or began - self.last_review < self.settings.get("night_review_seconds", 2)
                or base_cost + (self.review_cost if self.review_cost is not None else base_cost) > self.frame_budget):
            return False
        if any(item["cls"] in {LIVESTOCK, WILD} and item["confidence"] >= self.settings.get("review_confidence", 0.60)
               and self.zone.contains(item["box"], frame.shape) for item in detections):
            return False
        self.last_review = began
        start = monotonic()
        self.review_candidates = [item for item in self.review_detector.detect(frame)
                                  if item["raw_label"] == "animal" and self.zone.contains(item["box"], frame.shape)]
        elapsed = monotonic() - start
        self.review_cost = elapsed if self.review_cost is None else 0.8 * self.review_cost + 0.2 * elapsed
        self.review_passes += 1
        return True

    def detect(self, frame):
        height, width = frame.shape[:2]
        watch_x1, watch_y1 = int(width * self.zone.left), int(height * self.zone.top)
        watch_x2, watch_y2 = round(width * self.zone.right), round(height * self.zone.bottom)
        watch = frame[watch_y1:max(watch_y1 + 1, watch_y2), watch_x1:max(watch_x1 + 1, watch_x2)]
        preview = cv2.resize(watch, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        mean, contrast = cv2.meanStdDev(gray)
        brightness, spread = float(mean.item()), float(contrast.item())
        self.quality = FrameQuality(brightness, spread, spread < 5 or brightness < 10)

        start = monotonic()
        detections = self.detector.detect(frame)
        base_cost = monotonic() - start
        if self._review_if_due(frame, detections, start, base_cost):
            return detections

        target = self.detail_zone or self.zone
        x1, y1 = int(width * target.left), int(height * target.top)
        x2, y2 = round(width * target.right), round(height * target.bottom)
        mode = self.settings["crop_mode"]
        if mode == "off":
            return detections
        scan = self.settings.get("detail_scan", "legacy")
        crop_size = self.settings["crop_size"]
        if scan != "legacy":
            if self.window_shape != (height, width):
                self.window_shape = height, width
                self.windows = detail_windows((x1, y1, x2, y2), frame.shape, self.settings)
            if not self.windows:
                return detections
            x1, y1, x2, y2, crop_size = self.windows[self.crop_count % len(self.windows)]
        elif self.detail_zone is not None and self.settings.get("detail_tiles", 1) == 2:
            tile_left = self.crop_count % 2 == 0
            if x2 - x1 >= y2 - y1:
                span = round((x2 - x1) * 0.60)
                x1, x2 = (x1, x1 + span) if tile_left else (x2 - span, x2)
            else:
                span = round((y2 - y1) * 0.60)
                y1, y2 = (y1, y1 + span) if tile_left else (y2 - span, y2)
        crop = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        since_crop = start - self.last_crop
        large_crop = (crop.shape[0] * crop.shape[1] >= 0.72 * height * width if self.detail_zone is not None
                      else max(crop.shape[:2]) >= 0.83 * max(height, width))
        if ((scan == "legacy" and (max(crop.shape[:2]) < crop_size or large_crop))
                or since_crop < 1 / self.settings["max_crop_fps"]
                or base_cost + (self.crop_cost if self.crop_cost is not None else base_cost) > self.frame_budget):
            return detections

        if mode == "adaptive":
            candidate = any(
                item["cls"] != UNKNOWN and target.contains(item["box"], frame.shape)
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
