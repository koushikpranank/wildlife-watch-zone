"""Optional bear/deer detection policies for paced CPU monitoring."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from .boundary import Boundary
from .classes import LIVESTOCK, UNKNOWN, WILD
from .config import resolve
from .detector import build_detector
from .live_detector import crop_detections, merge_detections, overlap
from .zone import WatchZone


SPECIALIST_POLICIES = ("full", "guarded", "adaptive", "fence")


def low_resolution_infrared(frame):
    """Recognize small, near-monochrome views without a full-frame conversion."""
    if max(frame.shape[:2]) > 640:
        return False
    sample = frame[::16, ::16]
    return float(sample.mean()) >= 10 and float(np.ptp(sample, axis=2).mean()) <= 5


def conflicts_with_livestock(target, livestock_box):
    """A livestock box can cover most of a smaller wildlife false positive."""
    if overlap(target, livestock_box) >= 0.50:
        return True
    left, top, right, bottom = target
    area = (right - left) * (bottom - top)
    if area <= 0:
        return False
    covered = max(0, min(right, livestock_box[2]) - max(left, livestock_box[0])) * max(
        0, min(bottom, livestock_box[3]) - max(top, livestock_box[1]))
    return covered / area >= 0.85


class SpecialistSupplement:
    """Keep the primary model active and optionally save high-resolution passes."""

    def __init__(self, cfg, *, image_size, specialist_path, specialist_size=None, policy="full", build_primary=True):
        if policy not in SPECIALIST_POLICIES:
            raise ValueError("Unknown bear/deer specialist policy.")
        self.primary = build_detector(cfg, image_size=image_size) if build_primary else None
        specialist_cfg = deepcopy(cfg)
        specialist_cfg["detector"]["weights"] = str(specialist_path.resolve())
        specialist_cfg["class_map"] = {WILD: ["bear", "deer"]}
        self.thresholds = cfg.get("live", {}).get("specialist_min_confidence_by_label", {})
        if self.thresholds:
            specialist_cfg["detector"]["confidence"] = min(
                specialist_cfg["detector"]["confidence"], min(self.thresholds.values()))
        if policy in {"adaptive", "fence"}:
            specialist_cfg["detector"]["threads"] = cfg.get("live", {}).get("specialist_threads", 1)
        self.size = specialist_size or image_size
        self.standard_size = self.size
        self.standard_cfg = specialist_cfg
        settings = cfg.get("live", {})
        ir_weights = settings.get("ir_fence_weights")
        self.ir_cfg = None
        if policy == "fence" and ir_weights:
            self.ir_cfg = deepcopy(specialist_cfg)
            self.ir_cfg["detector"]["weights"] = str(resolve(cfg, ir_weights))
            self.ir_cfg["class_map"] = {WILD: ["animal"]}
        self.specialist = (build_detector(specialist_cfg, image_size=self.size) if self.ir_cfg is None else None)
        self.ir_selected = None
        self.model = Path(specialist_path).name
        self.threshold = cfg["decision"]["accept_confidence"]
        self.livestock_guard = cfg.get("live", {}).get("specialist_livestock_guard_confidence", 0.40)
        self.scan_stride = max(1, int(cfg.get("live", {}).get("specialist_scan_stride", 2)))
        self.low_light_stride = max(self.scan_stride, int(settings.get("specialist_low_light_stride", 4)))
        self.low_light_brightness = settings.get("specialist_low_light_brightness", 55)
        self.low_light_contrast = settings.get("specialist_low_light_contrast", 12)
        self.small_subject_area = settings.get("specialist_small_subject_area", 0.01)
        self.uncertain_confidence = settings.get("specialist_uncertain_confidence", 0.70)
        self.crop_scale = settings.get("specialist_crop_scale", 2.5)
        self.watch_zone = WatchZone(**cfg.get("watch_zone", {}))
        self.policy = policy
        self.fence = (Boundary.from_settings(settings, self.watch_zone)
                      if policy == "fence" and WILD in settings.get("boundary_groups", ()) else None)
        self.reset()

    def reset(self):
        self.shape = None
        self.sample = 0
        self.scans = self.skips = self.cow_rejections = 0
        self.roi_scans = self.full_frame_scans = 0
        self.analysis = {}
        self.reset_motion()

    def reset_motion(self):
        self.previous = None
        self.last_scan = self.sample - self.scan_stride if self.policy == "fence" else self.sample
        self.last_motion_sample = None
        self.hold_until = 0
        self.pending_track_box = None
        self.fence_source_is_ir = None

    def _select_fence_detector(self, frame, infrared=None):
        if self.ir_cfg is None or self.fence_source_is_ir is not None:
            return
        self.fence_source_is_ir = low_resolution_infrared(frame) if infrared is None else infrared
        if self.ir_selected == self.fence_source_is_ir:
            return
        self.specialist = None
        self.ir_selected = self.fence_source_is_ir
        config = self.ir_cfg if self.ir_selected else self.standard_cfg
        self.size = 352 if self.ir_selected else self.standard_size
        self.specialist = build_detector(config, image_size=self.size)
        self.model = Path(config["detector"]["weights"]).name

    def request_track_uncertainty(self, box):
        """Prioritize a high-resolution crop after a wildlife track weakens near the fence."""
        if box is not None:
            self.pending_track_box = tuple(box)

    def _scene_quality(self, frame):
        height, width = frame.shape[:2]
        zone = self.watch_zone
        x1, y1 = int(width * zone.left), int(height * zone.top)
        x2, y2 = round(width * zone.right), round(height * zone.bottom)
        roi = frame[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
        gray = cv2.cvtColor(cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return float(gray.mean()), float(gray.std())

    def _subject_region(self, frame, primary):
        if self.pending_track_box is not None:
            return self.pending_track_box, "track_uncertainty"
        height, width = frame.shape[:2]
        frame_area = width * height
        candidates = [item for item in primary if item["cls"] in {WILD, UNKNOWN}
                      and ((item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])
                           <= self.small_subject_area * frame_area
                           or item["confidence"] < self.uncertain_confidence)]
        if not candidates:
            return None, None
        item = max(candidates, key=lambda detection: (
            self.uncertain_confidence - detection["confidence"],
            -((detection["box"][2] - detection["box"][0])
              * (detection["box"][3] - detection["box"][1])),
        ))
        return item["box"], "small_or_uncertain_subject"

    def _crop_window(self, frame, box):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        side = max(128, round(max(x2 - x1, y2 - y1) * self.crop_scale))
        side = min(side, width, height)
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        left = max(0, min(width - side, round(center_x - side / 2)))
        top = max(0, min(height - side, round(center_y - side / 2)))
        return left, top, left + side, top + side, self.size

    def _schedule(self, frame, primary):
        gray = cv2.cvtColor(cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prior = self.previous
        self.previous = gray
        if prior is None:
            return "first_sample", 0.0
        brightness, contrast = self._scene_quality(frame)
        self.scene_quality = {"brightness": round(brightness, 1), "contrast": round(contrast, 1)}
        interval = self.sample - self.last_scan
        subject_box, subject_reason = self._subject_region(frame, primary)
        if self.pending_track_box is not None and interval >= self.scan_stride:
            self.next_region, self.next_region_type = subject_box, subject_reason
            return "track_uncertainty", 0.0
        if subject_box is not None and interval >= self.scan_stride:
            self.next_region, self.next_region_type = subject_box, subject_reason
            return "small_or_uncertain_subject", 0.0
        difference = cv2.absdiff(gray, prior)
        cutoff = max(12, int(np.median(difference)) + 9)
        motion = float(np.count_nonzero(difference >= cutoff) / difference.size)
        if motion >= 0.004:
            self.last_motion_sample = self.sample
            if interval >= self.scan_stride:
                self.next_region, self.next_region_type = None, None
                return "motion", motion
            return "motion_rate_limit", motion
        if (self.last_motion_sample is not None
                and self.sample - self.last_motion_sample <= self.scan_stride
                and interval >= self.scan_stride):
            self.next_region, self.next_region_type = None, None
            return "motion", motion
        if (brightness < self.low_light_brightness or contrast < self.low_light_contrast) \
                and interval >= self.low_light_stride:
            self.next_region, self.next_region_type = None, None
            return "low_light", motion
        if self.sample <= self.hold_until and self.sample - self.last_scan >= self.scan_stride:
            self.next_region, self.next_region_type = None, None
            return "recent_specialist_detection", motion
        if self.sample - self.last_scan >= 4:
            self.next_region, self.next_region_type = None, None
            return "periodic_scan", motion
        self.next_region, self.next_region_type = None, None
        return "quiet_sample", motion

    def _fence_scan_reason(self):
        if self.fence is None:
            return "no_wildlife_fence"
        if self.fence_source_is_ir:
            return "compact_infrared"
        if self.sample <= self.hold_until:
            return "fence_followup"
        if self.sample - self.last_scan >= self.scan_stride:
            return "fence_probe"
        return "fence_idle"

    def _near_fence(self, frame, proposals):
        height, width = frame.shape[:2]
        contour = self.fence.contour(width, height)
        # Observe the same lower box point the tracker tests against the fence.
        for item in proposals:
            threshold = self.thresholds.get(item["raw_label"], self.threshold)
            if self.sample > self.hold_until:
                threshold = max(.35, threshold)
            if item["confidence"] >= threshold:
                left, _, right, bottom = item["box"]
                distance = cv2.pointPolygonTest(contour, ((left + right) / 2, float(bottom)), True)
                if abs(distance) <= .25 * min(height, width):
                    return True
        return False

    def detect(self, frame, *, image_size=None):
        primary = self.primary.detect(frame, image_size=image_size)
        if frame is not None and frame.shape[:2] != self.shape:
            self.reset()
            self.shape = frame.shape[:2]
        self.sample += 1
        self.next_region, self.next_region_type = None, None
        reason, motion = "every_sample", 0.0
        if self.policy == "adaptive":
            reason, motion = self._schedule(frame, primary)
        elif self.policy == "fence":
            if self.fence is not None:
                self._select_fence_detector(frame)
            reason = self._fence_scan_reason()
        if reason in {"quiet_sample", "motion_rate_limit", "fence_idle", "no_wildlife_fence"}:
            self.skips += 1
            self._record(reason, motion, [])
            return primary
        self.scans += 1
        self.last_scan = self.sample
        if reason == "motion":
            self.last_motion_sample = None
        if self.next_region is not None:
            proposals = crop_detections(self.specialist, frame, self._crop_window(frame, self.next_region))
            proposals = [{**item, "pass": "night_specialist", "specialist_region": item.get("pass_region")}
                         for item in proposals]
            self.pending_track_box = None
            self.roi_scans = getattr(self, "roi_scans", 0) + 1
        else:
            proposals = self._full_frame(frame, image_size)
            self.full_frame_scans = getattr(self, "full_frame_scans", 0) + 1

        added, rejected, protected = self._filter_proposals(primary, proposals)
        self.cow_rejections += len(rejected)
        if self.policy == "fence" and self._near_fence(frame, added):
            # Two extra opportunities to confirm a visible crossing after a missed sample.
            self.hold_until = self.sample + 2
        elif self.policy == "adaptive" and any(item["confidence"] >= 0.55 for item in added):
            self.hold_until = self.sample + 4
        self._record(reason, motion, rejected)
        return self._merge(primary, added, protected)

    def recheck(self, frame, primary, *, infrared=False):
        """Run one externally scheduled auxiliary pass over a cached primary sample."""
        self._select_fence_detector(frame, infrared)
        added, _, protected = self._filter_proposals(primary, self._full_frame(frame))
        return self._merge(primary, added, protected)

    def _full_frame(self, frame, image_size=None):
        field = cv2.bilateralFilter(frame, 5, 15, 8) if self.fence_source_is_ir else frame
        return self.specialist.detect(field, image_size=image_size)

    def _filter_proposals(self, primary, proposals):
        protected = [box for box in primary if box["cls"] != UNKNOWN and box["confidence"] >= self.threshold]
        livestock = [box["box"] for box in primary if box["cls"] == LIVESTOCK
                     and box["confidence"] >= self.livestock_guard] if self.policy != "full" else ()
        non_target = [box["box"] for box in primary if box["cls"] == UNKNOWN] if self.policy != "full" else ()
        added, rejected = [], []
        for proposal in proposals:
            if self.fence_source_is_ir and proposal["raw_label"] != "animal":
                continue
            if any(conflicts_with_livestock(proposal["box"], animal) for animal in livestock):
                rejected.append({"label": proposal["raw_label"], "score": proposal["confidence"],
                                 "box_px": proposal["box"], "reason": "overlapping_primary_livestock"})
            elif any(conflicts_with_livestock(proposal["box"], item) for item in non_target):
                rejected.append({"label": proposal["raw_label"], "score": proposal["confidence"],
                                 "box_px": proposal["box"], "reason": "overlapping_primary_non_target"})
            elif not any(box["raw_label"] != proposal["raw_label"] and
                         overlap(box["box"], proposal["box"]) >= 0.5 for box in protected):
                added.append({**proposal, "pass": "night_specialist"})
        return added, rejected, protected

    def _merge(self, primary, added, protected):
        if self.policy == "fence":
            added = [{**item, "fence_only": True} for item in added
                     if not any(box["raw_label"] == item["raw_label"] and overlap(box["box"], item["box"]) >= 0.5
                                for box in protected)]
        return merge_detections(primary + added)

    def _record(self, reason, motion, rejected):
        self.analysis = {
            "weights": self.model, "policy": self.policy, "input_size": self.size,
            "reason": reason, "motion_fraction": round(motion, 4),
            "scan_stride": self.scan_stride,
            "low_light_stride": self.low_light_stride,
            "scene_quality": getattr(self, "scene_quality", {}),
            "scan_region": self.next_region_type,
            "roi_scans": getattr(self, "roi_scans", 0),
            "full_frame_scans": getattr(self, "full_frame_scans", 0),
            "confidence_by_label": self.thresholds,
            "scans": self.scans, "skipped_samples": self.skips, "cow_rejections": self.cow_rejections,
            "rejected_boxes": rejected,
        }
