"""Deterministic scan scheduling and tracking on shared replay detections."""

from functools import partial
import json
from pathlib import Path
import platform

import cv2

from scripts.crossing_metrics import aggregate, score_session
from scripts.primary_detection_cache import cached_rows, digest_file, open_replay, primary_cache, read_rows, write_row
from src.animal_tracks import AnimalTracker
from src.boundary import Boundary
from src.bytetrack_adapter import ByteTrackAssociation
from src.classes import HUMAN, LIVESTOCK, WILD
from src.config import COCO_PROFILE, load_config
from src.detector import build_detector
from src.live_profiles import apply_preset
from src.scan_budget import ScanBudget, periodic_deadlines
from src.specialist import SpecialistSupplement


TRACKER_MODES = {"current": "motion", "iou_only": "iou", "bytetrack": "motion"}
LEGACY_TRACKERS = {"motion": "current", "iou": "iou_only"}


def session_metadata(reference):
    site = reference.get("site") or reference["camera_site_id"]
    lighting = reference.get("lighting_mode")
    if lighting is None:
        infrared = any(tag.casefold() in {"infrared", "ir"} for tag in reference.get("conditions", ()))
        lighting = "ir" if infrared else "day"
    if lighting not in ("day", "ir"):
        raise ValueError(f"Expected day or ir lighting_mode for {reference['id']}.")
    return {"session": reference["id"], "site": site, "camera_site_id": reference.get("camera_site_id") or site,
            "lighting_mode": lighting, "scope": reference.get("scope"), "source_clip_id": reference.get("source_clip_id")}


def build_auxiliary(args, cfg, infrared):
    model = SpecialistSupplement(
        cfg, image_size=cfg["live"]["image_size"], specialist_path=args.night_specialist,
        specialist_size=args.specialist_size, policy="fence", build_primary=False,
    )
    return partial(model.recheck, infrared=infrared)


def make_tracker(cfg, boundary, mode):
    settings = cfg["live"]
    confidence = cfg["decision"]["accept_confidence"]
    sample_fps = settings["sample_fps"]
    assigner = ByteTrackAssociation(settings, confidence, sample_fps) if mode == "bytetrack" else None
    return AnimalTracker.from_settings(
        boundary, {**settings, "track_association": TRACKER_MODES[mode]}, confidence, sample_fps, assigner=assigner,
    )


def scan_trigger(sample, tracker, fence_buffer, confidence, infrared):
    width, height = sample["frame_size"]
    band = fence_buffer * min(width, height)
    contour = tracker.boundary.contour(width, height)
    for detection in sample["detections"]:
        if detection["cls"] not in tracker.groups:
            continue
        left, top, right, bottom = detection["box"]
        use_center = detection["cls"] == HUMAN and tracker.person_anchor == "center"
        anchor = ((left + right) / 2, (top + bottom) / 2 if use_center else float(bottom))
        if abs(cv2.pointPolygonTest(contour, anchor, True)) <= band:
            return "fence_proximity"
    if any(sample["seconds"] - track.seen <= tracker.timeout and track.detection["confidence"] < confidence
           for track in tracker.tracks.values()):
        return "low_track_confidence"
    return "ir" if infrared else None


def observe(tracker, sample, detections):
    if sample["degraded"]:
        tracker.reset()
        return detections, []
    width, height = sample["frame_size"]
    return tracker.update(detections, (height, width), sample["seconds"])


def scheduled_cache(directory, primary, media, cfg, boundary, args, infrared, fence_buffer, confidence):
    if args.schedule == "coco_only" or not args.max_aux_scans_per_hour:
        return primary
    signature = {
        "primary": primary.stem, "schedule": args.schedule, "cap": args.max_aux_scans_per_hour,
        "lighting_mode": "ir" if infrared else "day", "fence_buffer": fence_buffer,
        "track_confidence": confidence, "live": cfg["live"], "decision": cfg["decision"],
        "aux_sha256": digest_file(args.night_specialist),
        "ir_sha256": digest_file(args.ir_fence_weights) if args.ir_fence_weights else None,
    }

    def build(stream):
        timestamps = (sample["seconds"] * 1000 for sample in read_rows(primary))
        budget = ScanBudget(args.schedule, args.max_aux_scans_per_hour,
                            periodic_deadlines(timestamps, args.max_aux_scans_per_hour))
        # Hold the scheduling track state fixed across all tracker ablations.
        scheduler_tracker = make_tracker(cfg, boundary, "current") if args.schedule == "selective_recheck" else None
        auxiliary = build_auxiliary(args, cfg, infrared)
        summary = {}
        decoded_index = -1
        with open_replay(media) as capture:
            for sample in read_rows(primary, summary):
                trigger = (scan_trigger(sample, scheduler_tracker, fence_buffer, confidence, infrared)
                           if scheduler_tracker is not None else None)
                reason = budget.claim(sample["seconds"] * 1000, trigger)
                if reason:
                    while decoded_index < sample["frame_index"]:
                        ok, frame = capture.read()
                        if not ok:
                            raise ValueError(f"Video ended before cached frame {sample['frame_index']} in {media}.")
                        decoded_index += 1
                    sample["detections"] = auxiliary(frame, sample["detections"])
                if scheduler_tracker is not None:
                    observe(scheduler_tracker, sample, sample["detections"])
                write_row(stream, {**sample, "aux_trigger": trigger, "aux_reason": reason})
        return {**summary, "aux_scans_used": budget.used}

    return cached_rows(directory, "scheduled", signature, build)


def trace_sample(sample, detections):
    width, height = sample["frame_size"]
    boxes = [{
        "track_id": item.get("track_id"),
        "box": [coord / (height if index % 2 else width) for index, coord in enumerate(item["box"])],
        "label": item["raw_label"], "confidence": item["confidence"],
        "pass": item.get("pass", "full_frame"), "fence": item.get("fence_trace"),
    } for item in detections]
    return {
        "frame_index": sample["frame_index"], "frame_size": sample["frame_size"], "seconds": sample["seconds"],
        "boxes": boxes, "tracks": [box for box in boxes if box["track_id"] is not None],
        "aux_trigger": sample.get("aux_trigger"), "aux_reason": sample.get("aux_reason"),
    }


def score_cached_tracker(cache, target, reference, tracker, fence_buffer, max_delay):
    alerts, runtime = [], {}
    target.mkdir(parents=True, exist_ok=True)
    trace_path = target / "tracks.jsonl"
    with trace_path.open("w", encoding="utf-8") as stream:
        for sample in read_rows(cache, runtime):
            detections, exits = observe(tracker, sample, sample["detections"])
            write_row(stream, trace_sample(sample, detections))
            alerts.extend({"status": "ANIMAL EXIT", "source_seconds": sample["seconds"], "track_id": item["track_id"]}
                          for item in exits if item["cls"] != HUMAN)
    with trace_path.open(encoding="utf-8") as stream:
        metrics = score_session(reference, map(json.loads, stream), alerts, max_delay=max_delay,
                                fence_buffer=fence_buffer)
    metrics["aux_scans_used"] = runtime.get("aux_scans_used", 0)
    result = {**session_metadata(reference), "metrics": metrics,
              "runtime": {**runtime, "alerts": alerts}, "detection_cache": cache.name}
    (target / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_experiment(args, selected, model, check_inputs):
    import psutil

    name, weights = model
    trackers = args.tracker
    keys = [name] if len(trackers) == 1 else [f"{name}-{mode}" for mode in trackers]
    results = {key: [] for key in keys}
    cfg = load_config()
    cfg["detector"].update(weights=str(Path(weights).resolve()), device="cpu")
    cfg["class_map"] = COCO_PROFILE["class_map"]
    apply_preset(cfg, args.profile)
    cv2.setNumThreads(1)
    live = cfg["live"]
    live.update(boundary_mode="polygon", boundary_arming=args.boundary_arming,
                boundary_short_exit=args.short_observed_exits, specialist_size=args.specialist_size)
    for field in ("specialist_weights", "ir_fence_weights", "night_review_weights"):
        live.pop(field, None)
    if args.ir_fence_weights:
        live["ir_fence_weights"] = str(args.ir_fence_weights.resolve())
    if args.night_specialist is None:
        live.pop("specialist_min_confidence_by_label", None)
    fence_buffer = live.get("experiment_fence_buffer", live.get("boundary_margin", 0.015))
    confidence = live.get("specialist_uncertain_confidence", 0.70)
    if not 0 <= fence_buffer <= 0.5 or not 0 <= confidence <= 1:
        raise ValueError("Invalid live.experiment_fence_buffer or live.specialist_uncertain_confidence.")
    directory = args.primary_cache or args.output / "cache"
    for reference in selected:
        media = args.media / reference["file"]
        check_inputs(reference, media)
        boundary = Boundary(reference["boundary"])
        live.update(boundary_points=boundary.points, boundary_groups=reference.get("groups", [LIVESTOCK, WILD]))
        infrared = session_metadata(reference)["lighting_mode"] == "ir"
        primary = primary_cache(directory, media, cfg, lambda: build_detector(cfg, image_size=live["image_size"]),
                                reference.get("frame_count"))
        cache = scheduled_cache(directory, primary, media, cfg, boundary, args, infrared, fence_buffer, confidence)
        for key, mode in zip(keys, trackers, strict=True):
            target = args.output / key / reference["id"]
            tracker = make_tracker(cfg, boundary, mode)
            results[key].append(score_cached_tracker(cache, target, reference, tracker, fence_buffer,
                                                    args.max_alert_delay))

    summary = {
        "evaluation_mode": "deterministic_source_time",
        "host": {"platform": platform.platform(), "cpu": platform.processor(),
                 "ram_mib": round(psutil.virtual_memory().total / 2**20)},
        "profile": args.profile, "sample_fps": live["sample_fps"],
        "schedule": args.schedule, "max_aux_scans_per_hour": args.max_aux_scans_per_hour,
        "primary_image_size": live["image_size"], "boundary_arming": args.boundary_arming,
        "max_alert_delay_s": args.max_alert_delay, "fence_buffer": fence_buffer,
        "uncertain_track_confidence": confidence, "tracker_modes": trackers,
        "specialist_size": args.specialist_size or live["image_size"],
        "aux_weights_sha256": digest_file(args.night_specialist) if args.night_specialist else None,
        "ir_weights_sha256": digest_file(args.ir_fence_weights) if args.ir_fence_weights else None,
        "latency_clock": "matched_exit_source_time", "models": {},
        "resource_measurement": "none_cached_source_time",
    }
    weights_sha256 = digest_file(Path(weights))
    for key, mode in zip(keys, trackers, strict=True):
        rows = results[key]
        metrics = aggregate([row["metrics"] for row in rows])
        metrics["aux_scans_used"] = sum(row["metrics"]["aux_scans_used"] for row in rows)
        summary["models"][key] = {
            "tracker": mode, "weights_sha256": weights_sha256,
            "metrics": metrics, "sessions": rows,
        }
    path = args.output / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Run summary: {path}")
