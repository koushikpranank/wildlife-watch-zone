"""Select a bounded extra watch-zone pass on the CPU."""

from dataclasses import dataclass, replace
from math import hypot
from time import monotonic

import cv2

from .classes import LIVESTOCK, UNKNOWN, WILD

DETAIL_SCANS = {"legacy": "Single area or two tiles", "grid": "Overlapping grid", "multiscale": "Wide + overlapping grid"}
MIN_BRIGHTNESS = 10
MIN_CONTRAST = 5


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
    edge_detail: float = 0
    minimum_brightness: float = MIN_BRIGHTNESS
    minimum_contrast: float = MIN_CONTRAST
    warnings: tuple[str, ...] = ()


def _quality_view(frame, zone):
    height, width = frame.shape[:2]
    x1, y1 = int(width * zone.left), int(height * zone.top)
    x2, y2 = round(width * zone.right), round(height * zone.bottom)
    watch = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    return cv2.cvtColor(cv2.resize(watch, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def measure_quality(frame, zone):
    gray = _quality_view(frame, zone)
    mean, contrast = cv2.meanStdDev(gray)
    brightness, spread = float(mean.item()), float(contrast.item())
    # A diagnostic for the downsampled region. Scene texture also affects this value.
    detail = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    warnings = []
    if brightness < MIN_BRIGHTNESS:
        warnings.append("too_dark")
    if spread < MIN_CONTRAST:
        warnings.append("possible_obstruction")
    return FrameQuality(brightness, spread, bool(warnings), detail, warnings=tuple(warnings))


class CameraQuality:
    """Compare textured watch-area views with a session reference at a low rate."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None
        self.last_check = float("-inf")
        self.suspect = 0
        self.scene_warning = None

    def update(self, frame, zone, quality, now):
        warnings = list(quality.warnings)
        if not quality.degraded and quality.edge_detail < 12:
            warnings.append("possible_blur")
        if not quality.degraded and now - self.last_check >= 1:
            self.last_check = now
            view = _quality_view(frame, zone).astype("float32")
            if self.reference is None and quality.edge_detail >= 12:
                self.reference = view
            elif self.reference is not None:
                shift, response = cv2.phaseCorrelate(self.reference, view)
                displaced = response > 0.22 and hypot(*shift) >= 5
                obscured = response < 0.10
                warning = "camera_position_changed" if displaced else "scene_changed_or_blocked" if obscured else None
                if warning and warning == self.scene_warning:
                    self.suspect += 1
                else:
                    self.scene_warning = warning
                    self.suspect = int(warning is not None)
        if self.suspect >= 3 and self.scene_warning:
            warnings.append(self.scene_warning)
        return replace(quality, warnings=tuple(warnings))


def crop_detections(detector, frame, window):
    x1, y1, x2, y2, size = window
    remapped = []
    for item in detector.detect(frame[y1:y2, x1:x2], image_size=size):
        left, top, right, bottom = item["box"]
        remapped.append({**item, "box": (left + x1, top + y1, right + x1, bottom + y1),
                         "pass": "detail_crop", "pass_region": (x1, y1, x2, y2), "pass_input_size": size})
    return remapped


class ZoneDetector:
    def __init__(self, detector, zone, settings, sampling_fps, *, detail_zone=None, review_detector=None,
                 crop_detector=None):
        self.detector = detector
        self.crop_detector = detector if crop_detector is None else crop_detector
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
        self.analysis = {}
        self.camera_quality = CameraQuality()
        self.track_region = None

    def request_track_uncertainty(self, box, crop_box=None):
        """Pass an uncertain fence track to an optional specialist model."""
        request = getattr(self.detector, "request_track_uncertainty", None)
        if request is not None:
            request(box)
        self.track_region = crop_box

    def _review_if_due(self, frame, detections, began, base_cost):
        self.review_candidates = []
        mode = self.settings.get("night_review_mode", "auto")
        if self.review_detector is None or mode == "off":
            self.analysis["night_review"] = "off"
            return False
        if mode == "auto" and self.quality.brightness > self.settings.get("night_review_brightness", 100):
            self.analysis["night_review"] = "above_brightness_gate"
            return False
        if began - self.last_review < self.settings.get("night_review_seconds", 2):
            self.analysis["night_review"] = "rate_limit"
            return False
        if base_cost + (self.review_cost if self.review_cost is not None else base_cost) > self.frame_budget:
            self.analysis["night_review"] = "frame_budget"
            return False
        if any(item["cls"] in {LIVESTOCK, WILD} and item["confidence"] >= self.settings.get("review_confidence", 0.60)
               and self.zone.contains(item["box"], frame.shape) for item in detections):
            self.analysis["night_review"] = "qualifying_primary_animal"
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
        self.quality = self.camera_quality.update(frame, self.zone, measure_quality(frame, self.zone), monotonic())
        self.analysis = {"passes": [{"type": "full_frame", "region_px": [0, 0, width, height],
                                    "input_size": self.settings.get("image_size")}],
                         "detail": "off", "night_review": "not_run"}

        start = monotonic()
        detections = self.detector.detect(frame)
        base_cost = monotonic() - start
        if specialist := getattr(self.detector, "analysis", None):
            self.analysis["specialist"] = specialist
        if self._review_if_due(frame, detections, start, base_cost):
            self.analysis.update(detail="time_given_to_night_review", night_review="candidate_check")
            self.analysis["night_candidates"] = [
                {"label": item["raw_label"], "score": item["confidence"], "box_px": item["box"]}
                for item in self.review_candidates
            ]
            return detections

        target = self.detail_zone or self.zone
        x1, y1 = int(width * target.left), int(height * target.top)
        x2, y2 = round(width * target.right), round(height * target.bottom)
        mode = self.settings["crop_mode"]
        if mode == "off":
            return detections
        scan = self.settings.get("detail_scan", "legacy")
        crop_size = self.settings["crop_size"]
        if mode == "track":
            if self.track_region is None or self.quality.degraded:
                self.analysis["detail"] = "no_usable_track_region"
                return detections
            left, top, right, bottom = self.track_region
            pad_x, pad_y = max(24, right - left), max(24, bottom - top)
            x1, y1 = max(0, int(left - pad_x)), max(0, int(top - pad_y))
            x2, y2 = min(width, int(right + pad_x)), min(height, int(bottom + pad_y))
            if min(x2 - x1, y2 - y1) < 32 or (x2 - x1) * (y2 - y1) > width * height * 0.60:
                self.analysis["detail"] = "no_usable_track_region"
                return detections
        elif scan != "legacy":
            if self.window_shape != (height, width):
                self.window_shape = height, width
                self.windows = detail_windows((x1, y1, x2, y2), frame.shape, self.settings)
            if not self.windows:
                self.analysis["detail"] = "no_usable_window"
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
        if mode != "track" and scan == "legacy" and (max(crop.shape[:2]) < crop_size or large_crop):
            self.analysis["detail"] = "no_usable_window"
            return detections
        if since_crop < 1 / self.settings["max_crop_fps"]:
            self.analysis["detail"] = "rate_limit"
            return detections
        if base_cost + (self.crop_cost if self.crop_cost is not None else base_cost) > self.frame_budget:
            self.analysis["detail"] = "frame_budget"
            return detections

        if mode == "adaptive":
            candidate = any(
                item["cls"] != UNKNOWN and target.contains(item["box"], frame.shape)
                and (item["confidence"] < 0.7
                     or (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])
                     < 0.015 * width * height)
                for item in detections
            )
            if not candidate and self.quality.brightness >= 55 and since_crop < self.settings["probe_seconds"]:
                self.analysis["detail"] = "probe_interval"
                return detections
            if self.quality.degraded:
                self.analysis["detail"] = "poor_visibility"
                return detections

        self.last_crop = start
        began = monotonic()
        extra = crop_detections(self.crop_detector, frame, (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2), crop_size))
        observed = monotonic() - began
        self.crop_cost = observed if self.crop_cost is None else 0.8 * self.crop_cost + 0.2 * observed
        self.crop_count += 1
        self.analysis["detail"] = "ran"
        self.analysis["passes"].append({"type": "detail_crop", "region_px": [x1, y1, x2, y2],
                                        "input_size": crop_size})
        return merge_detections(detections + extra)
