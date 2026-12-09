"""Analyze photos and recordings for activity inside a software watch zone."""

from __future__ import annotations

from pathlib import Path

import cv2

from .annotate import draw
from .classes import HUMAN, LABELS
from .confirm import TemporalConfirmer
from .config import load_config, resolve
from .decision import WILDLIFE_STATUSES, decide
from .detector import build_detector
from .event_log import EventLog
from .zone import WatchZone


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
    inside = [d for d in detections if d["in_zone"]]
    present = {d["cls"] for d in inside if d["confidence"] >= confirmer.tc}
    confirmed = confirmer.update(inside) & present
    if HUMAN in present:
        confirmed.add(HUMAN)
    status, reason = decide(confirmed)
    confidence = max((d["confidence"] for d in inside), default=0.0)
    return detections, confirmed, status, reason, confidence


def process_image(path, cfg=None, out_dir=None, detector=None):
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
    detections, confirmed, status, reason, confidence = inspect_frame(frame, detector, zone, confirmer)
    event_number = 1 if status in WILDLIFE_STATUSES else None
    annotated = draw(frame, detections, zone, status)
    out_path = out_dir / f"{path.stem}_result.jpg"
    if not cv2.imwrite(str(out_path), annotated):
        raise OSError(f"Could not write image: {out_path}")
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
    }


def _video_writer(output, stem, fps, dimensions):
    for extension, codec, mime in (("webm", "VP80", "video/webm"), ("mp4", "mp4v", "video/mp4")):
        path = output / f"{stem}_result.{extension}"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, dimensions)
        if writer.isOpened():
            return writer, path, mime
        writer.release()
    raise OSError("OpenCV could not open a video encoder.")


def process_video(path, cfg=None, out_dir=None, max_seconds=None, progress=None):
    """Return the annotated recording, per-frame log, and wildlife intervals."""
    cfg = cfg or load_config()
    path = Path(path)
    out_dir = Path(out_dir or resolve(cfg, cfg["logging"]["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = build_detector(cfg)
    zone, confirmer, log = _new_parts(cfg)
    capture = cv2.VideoCapture(str(path))
    writer = None
    rows, wildlife_events = [], []
    previous_wildlife = False
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        src_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, round(src_fps / cfg["decision"]["sample_fps"]))
        writer, out_path, mime = _video_writer(out_dir, path.stem, src_fps / step, (width, height))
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
            detections, confirmed, status, reason, confidence = inspect_frame(frame, detector, zone, confirmer)
            wildlife = status in WILDLIFE_STATUSES
            if wildlife:
                if not previous_wildlife:
                    wildlife_events.append({
                        "event": len(wildlife_events) + 1,
                        "first_seen_s": round(seconds, 2),
                        "last_seen_s": round(seconds, 2),
                        "person_seen": False,
                    })
                event = wildlife_events[-1]
                event["last_seen_s"] = round(seconds, 2)
                event["person_seen"] |= HUMAN in confirmed
            previous_wildlife = wildlife
            event_number = len(wildlife_events) if wildlife else None
            rows.append(log.add(path.name, frame_index, seconds, zone, confirmed, confidence,
                                status, event_number, reason))
            writer.write(draw(frame, detections, zone, status, extra=f"{seconds:.1f}s"))
            if progress and total:
                progress(min(1.0, (frame_index + 1) / total))
        if not rows:
            raise ValueError("The video does not contain any readable frames.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    return {
        "source": str(path),
        "frames_processed": len(rows),
        "annotated_path": str(out_path),
        "video_mime": mime,
        "events": rows,
        "wildlife_events": wildlife_events,
        "log_path": str(log.path),
    }
