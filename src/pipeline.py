"""Analyze photos and recordings for activity inside a software watch zone."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import cv2

from .annotate import draw
from .animal_tracks import AnimalTracker
from .boundary import Boundary
from .classes import HUMAN, LABELS, LIVESTOCK, WILD
from .confirm import TemporalConfirmer, detection_threshold
from .config import load_config, resolve
from .decision import WILDLIFE_STATUSES, decide
from .detector import build_detector
from .event_log import EventLog
from .explain import decision_trace, occlusion_probe, tracker_events, write_json
from .live_detector import crop_detections, detail_windows, measure_quality, merge_detections
from .zone import WatchZone


class OfflineDetector:
    """Run the full frame and optionally scan all overlapping detail tiles."""

    def __init__(self, detector, zone, cfg, detail, image_size):
        self.detector = detector
        self.zone = zone
        self.detail = detail
        self.image_size = image_size
        settings = cfg.get("offline", {})
        self.target = WatchZone(**settings["detail_zone"]) if "detail_zone" in settings else zone
        self.settings = {"detail_scan": "grid", "detail_grid": (2, 3), "detail_overlap": 0.25,
                         "crop_size": 512, **settings}
        grid = self.settings["detail_grid"]
        crop_size = self.settings["crop_size"]
        if detail and (not isinstance(grid, (list, tuple)) or len(grid) != 2
                       or any(type(side) is not int or not 1 <= side <= 4 for side in grid)
                       or not 0 <= self.settings["detail_overlap"] <= 0.5
                       or type(crop_size) is not int or not 32 <= crop_size <= 960 or crop_size % 32):
            raise ValueError("Offline detail needs a 1–4 row and column grid, overlap from 0 to 0.5, "
                             "and a crop size from 32 to 960 pixels divisible by 32.")

    def detect(self, frame):
        height, width = frame.shape[:2]
        self.quality = measure_quality(frame, self.zone)
        self.analysis = {"detail": "off", "passes": [
            {"type": "full_frame", "region_px": [0, 0, width, height], "input_size": self.image_size}
        ]}
        results = self.detector.detect(frame)
        if not self.detail:
            return results
        bounds = (int(width * self.target.left), int(height * self.target.top),
                  round(width * self.target.right), round(height * self.target.bottom))
        windows = detail_windows(bounds, frame.shape, self.settings)
        self.analysis["detail"] = "ran" if windows else "no_usable_window"
        for *region, size in windows:
            results.extend(crop_detections(self.detector, frame, (*region, size)))
            self.analysis["passes"].append({"type": "detail_crop", "region_px": region, "input_size": size})
        return merge_detections(results) if windows else results


def _new_parts(cfg):
    decision = cfg["decision"]
    zone = WatchZone(**cfg.get("watch_zone", {}))
    confirmer = TemporalConfirmer(
        decision["confirm_frames"], decision["buffer_frames"], decision["accept_confidence"]
    )
    log = EventLog(resolve(cfg, cfg["logging"]["event_log"]))
    return zone, confirmer, log


def inspect_frame(frame, detector, zone, confirmer):
    detections = [
        {**detection, "in_zone": zone.contains(detection["box"], frame.shape)}
        for detection in detector.detect(frame)
    ]
    inside = [d for d in detections if d["in_zone"] and not d.get("fence_only")]
    present = {d["cls"] for d in inside
               if d["confidence"] >= detection_threshold(d, confirmer.tc, confirmer.specialist_tc)}
    confirmed = confirmer.update(inside) & present
    if HUMAN in present:
        confirmed.add(HUMAN)
    status, reason = decide(confirmed)
    confidence = max((d["confidence"] for d in inside), default=0.0)
    return detections, confirmed, status, reason, confidence


def explain_sample(frame, detections, confirmed, status, reason, zone, confirmer, detector, cfg):
    return {**decision_trace(detections, confirmed, status, reason, zone, confirmer, frame.shape),
            "quality": asdict(detector.quality), "analysis": detector.analysis,
            "model": Path(cfg["detector"]["weights"]).name,
            "detector_score_threshold": cfg["detector"]["confidence"],
            "detector_iou_threshold": cfg["detector"]["iou"]}


def process_image(path, cfg=None, out_dir=None, detector=None, *, detail=False, probe=False):
    """Return the locations, watch zone status, and saved image for one photo."""
    cfg = cfg or load_config()
    path = Path(path)
    out_dir = Path(out_dir or resolve(cfg, cfg["logging"]["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    photo_size = cfg["detector"].get("photo_image_size")
    if photo_size is not None and max(frame.shape[:2]) < photo_size:
        photo_size = None
    detector = detector or build_detector(cfg, image_size=photo_size)
    zone, confirmer, log = _new_parts(cfg)
    confirmer.k = 1
    scanner = OfflineDetector(detector, zone, cfg, detail, photo_size or cfg["detector"]["image_size"])
    detections, confirmed, status, reason, confidence = inspect_frame(frame, scanner, zone, confirmer)
    trace = explain_sample(frame, detections, confirmed, status, reason, zone, confirmer, scanner, cfg)
    trace["source"] = path.name
    event_number = 1 if status in WILDLIFE_STATUSES else None
    annotated = draw(frame, detections, zone, status)
    out_path = out_dir / f"{path.stem}_result.jpg"
    if not cv2.imwrite(str(out_path), annotated):
        raise OSError(f"Could not write image: {out_path}")
    probe_path = None
    if probe:
        candidates = [item for item in detections if item["cls"] in {LIVESTOCK, WILD}
                      and min(item["box"][2] - item["box"][0], item["box"][3] - item["box"][1]) >= 6]
        if candidates:
            target = max(candidates, key=lambda item: item["confidence"])
            trace["sensitivity"], overlay = occlusion_probe(frame, detector, target)
            probe_path = out_dir / f"{path.stem}_sensitivity.jpg"
            if not cv2.imwrite(str(probe_path), overlay):
                raise OSError(f"Could not write sensitivity image: {probe_path}")
        else:
            trace["sensitivity"] = {"method": "occlusion_sensitivity",
                                    "skipped": "No mapped animal box large enough for the test."}
    trace_path = out_dir / f"{path.stem}_explanation.json"
    write_json(trace_path, trace)
    log.add(path.name, 0, 0.0, zone, confirmed, confidence, status, event_number, reason)

    return {
        "source": str(path),
        "detections": detections,
        "confirmed": sorted(confirmed),
        "status": status,
        "reason": reason,
        "annotated_path": str(out_path),
        "summary": ", ".join(LABELS[c] for c in sorted(confirmed)) or "No confirmed activity",
        "log_path": str(log.path),
        "explanation": trace, "explanation_path": str(trace_path),
        "sensitivity_path": str(probe_path) if probe_path else None,
    }


def _video_writer(output, stem, fps, dimensions):
    for extension, codec, mime in (("webm", "VP80", "video/webm"), ("mp4", "mp4v", "video/mp4")):
        path = output / f"{stem}_result.{extension}"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, dimensions)
        if writer.isOpened():
            return writer, path, mime
        writer.release()
    raise OSError("OpenCV could not open a video encoder.")


def process_video(path, cfg=None, out_dir=None, max_seconds=None, progress=None, *,
                  detector=None, detail=False, retain_rows=True, timeline_limit=None):
    """Return the annotated recording, per-frame log, and wildlife intervals."""
    cfg = cfg or load_config()
    path = Path(path)
    out_dir = Path(out_dir or resolve(cfg, cfg["logging"]["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_fps = cfg["decision"]["sample_fps"]
    if not isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Video sampling rate must be positive.")
    if max_seconds is not None and (not isfinite(max_seconds) or max_seconds < 0):
        raise ValueError("Video duration limit must be zero or positive.")
    if timeline_limit is not None and (type(timeline_limit) is not int or timeline_limit <= 0):
        raise ValueError("The timeline display limit must be a positive integer.")
    zone, confirmer, log = _new_parts(cfg)
    boundary = Boundary.from_settings(cfg.get("live", {}), zone)
    capture = cv2.VideoCapture(str(path))
    writer = None
    trace_handle = None
    rows = []
    wildlife_events, fence_events = deque(maxlen=timeline_limit), deque(maxlen=timeline_limit)
    count = wildlife_count = fence_count = 0
    previous_wildlife = False
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        src_fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(src_fps) or src_fps <= 0:
            src_fps = 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(src_fps / sample_fps))
        analyzed_fps = src_fps / step
        tracker = (AnimalTracker.from_settings(boundary, cfg["live"], confirmer.tc, analyzed_fps)
                   if boundary else None)
        scanner = OfflineDetector(detector or build_detector(cfg), zone, cfg, detail, cfg["detector"]["image_size"])
        trace_path = out_dir / f"{path.stem}_explanations.jsonl"
        frame_index = -1
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % step:
                continue
            seconds = frame_index / src_fps
            if max_seconds and seconds > max_seconds:
                break
            if writer is None:
                height, width = frame.shape[:2]
                # Common OpenCV encoders crop odd dimensions. Pad instead to keep the edge pixels.
                writer, out_path, mime = _video_writer(out_dir, path.stem, analyzed_fps,
                                                       (width + width % 2, height + height % 2))
                trace_handle = trace_path.open("w", encoding="utf-8")
            if frame.shape[:2] != (height, width):
                raise ValueError("The video changed resolution. Split it into fixed-resolution clips.")
            detections, confirmed, status, reason, confidence = inspect_frame(frame, scanner, zone, confirmer)
            crossings = []
            if tracker is not None:
                if scanner.quality.degraded:
                    tracker.reset()
                else:
                    detections, exits = tracker.update(detections, frame.shape, seconds)
                    crossings = tracker_events(detections, exits)
                    fence_events.extend({"source_seconds": seconds, **event} for event in crossings)
                    fence_count += len(crossings)
            trace = explain_sample(frame, detections, confirmed, status, reason, zone, confirmer, scanner, cfg)
            trace.update(source=path.name, frame_index=frame_index, source_seconds=seconds, fence_events=crossings,
                         fence_outline=list(boundary.points) if boundary else None,
                         fence_state=("off" if tracker is None else
                                      "reset_poor_visibility" if scanner.quality.degraded else "tracking"))
            trace_handle.write(json.dumps(trace, allow_nan=False) + "\n")
            wildlife = status in WILDLIFE_STATUSES
            if wildlife:
                if not previous_wildlife:
                    wildlife_count += 1
                    wildlife_events.append({
                        "event": wildlife_count,
                        "first_seen_s": round(seconds, 2),
                        "last_seen_s": round(seconds, 2),
                        "person_seen": False,
                    })
                event = wildlife_events[-1]
                event["last_seen_s"] = round(seconds, 2)
                event["person_seen"] |= HUMAN in confirmed
            previous_wildlife = wildlife
            event_number = wildlife_count if wildlife else None
            row = log.add(path.name, frame_index, seconds, zone, confirmed, confidence,
                          status, event_number, reason)
            if retain_rows:
                rows.append(row)
            count += 1
            label = f"{seconds:.1f}s"
            if crossings:
                label += " | " + ", ".join(f"{event['status']} #{event['track_id']}" for event in crossings)
            annotation = draw(frame, detections, zone, status, extra=label, boundary=boundary)
            writer.write(cv2.copyMakeBorder(annotation, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
                         if width % 2 or height % 2 else annotation)
            if progress and total:
                progress(min(1.0, (frame_index + 1) / total))
        if not count:
            raise ValueError("The video does not contain any readable frames.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if trace_handle is not None:
            trace_handle.close()

    return {
        "source": str(path),
        "frames_processed": count,
        "source_fps": src_fps, "analyzed_fps": analyzed_fps,
        "annotated_path": str(out_path),
        "video_mime": mime,
        "events": rows,
        "wildlife_events": list(wildlife_events), "wildlife_event_count": wildlife_count,
        "fence_events": list(fence_events), "fence_event_count": fence_count, "explanation_path": str(trace_path),
        "last_explanation": trace,
        "log_path": str(log.path),
    }
