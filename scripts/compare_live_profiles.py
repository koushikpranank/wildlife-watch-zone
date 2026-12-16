"""Measure paced CPU/RAM or audit manually labeled frames with a live profile."""

import argparse
import csv
import json
from pathlib import Path
from statistics import quantiles
import sys
from time import monotonic, process_time, sleep

import cv2
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.benchmark_labels import check_targets  # noqa: E402
from src.boundary import Boundary  # noqa: E402
from src.config import load_config  # noqa: E402
from src.detector import build_detector  # noqa: E402
from src.live import EXIT, LiveSession  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from src.live_detector import DETAIL_SCANS, ZoneDetector  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402
from src.zone import WatchZone  # noqa: E402


def replay(path, cfg, *, sample_observer=None, timeout=600):
    process = psutil.Process()
    idle_bytes = process.memory_info().rss
    peak_bytes = idle_bytes
    session = LiveSession(VideoSource.replay(path), cfg, sample_observer=sample_observer, render_preview=False)
    session.start()
    start = monotonic()
    wall_start = cpu_start = None
    last_sample = 0
    latencies = []
    review_hits = []
    try:
        while session.running():
            now = monotonic()
            if now - start > timeout:
                raise TimeoutError(f"Replay did not finish inside {timeout:g} seconds.")
            snapshot = session.snapshot()
            if wall_start is None and snapshot["captured"]:
                wall_start, cpu_start = now, process_time()
            peak_bytes = max(peak_bytes, process.memory_info().rss)
            if snapshot["analyzed"] > last_sample:
                latencies.append(snapshot["last_result"]["frame_to_result_ms"])
                last_sample = snapshot["analyzed"]
            hit = snapshot["last_review"]
            if hit and (not review_hits or review_hits[-1] != hit["source_seconds"]):
                review_hits.append(hit["source_seconds"])
            sleep(0.04)
        wall_end, cpu_end = monotonic(), process_time()
        snapshot = session.snapshot()
    finally:
        session.stop()
        session.thread.join(6)
    if wall_start is None or snapshot["state"] != "ENDED":
        raise RuntimeError(f"Replay ended in {snapshot['state']} ({snapshot['error']}).")
    alerts = []
    if snapshot["alert_count"]:
        with (session.output / "alerts.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                alerts.append({
                    "status": row["status"],
                    "source_seconds": float(row["source_seconds"]) if row["source_seconds"] else "",
                    "frame_to_alert_ms": float(row["frame_to_alert_ms"]) if row["frame_to_alert_ms"] else "",
                    "track_id": int(row["track_id"]) if row["track_id"] else "",
                })
    specialist = snapshot["last_result"].get("explanation", {}).get("analysis", {}).get("specialist", {})
    return {
        "cpu_one_core_pct": round(100 * (cpu_end - cpu_start) / (wall_end - wall_start), 2),
        "idle_rss_mib": round(idle_bytes / 2**20, 1), "sampled_peak_rss_mib": round(peak_bytes / 2**20, 1),
        "wall_seconds": round(wall_end - wall_start, 2),
        "p95_ms": round(quantiles(latencies, n=100, method="inclusive")[94], 1) if len(latencies) > 1 else None,
        "captured": snapshot["captured"], "analyzed": snapshot["analyzed"],
        "discarded_after_selection": snapshot["discarded_after_selection"],
        "timing": snapshot["timing"],
        "detail_passes": snapshot["last_result"]["crop_passes"],
        "night_passes": snapshot["last_result"]["review_passes"], "night_review_seconds": review_hits,
        **{name: specialist[name] for name in ("scans", "skipped_samples", "cow_rejections") if name in specialist},
        "alerts": alerts,
    }


def audit(path, cfg, references):
    settings = cfg["live"]
    confidence = cfg["decision"]["accept_confidence"]
    model = build_detector(cfg, image_size=settings["image_size"])
    capture = cv2.VideoCapture(str(path))
    output = []
    try:
        for index, sample in enumerate(references):
            capture.set(cv2.CAP_PROP_POS_MSEC, sample["time_s"] * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Unable to decode audit timestamp {sample['time_s']}s.")
            marked = settings.get("detail_zone")
            detector = ZoneDetector(model, WatchZone(**cfg["watch_zone"]), settings, settings["sample_fps"],
                                    detail_zone=WatchZone(**marked) if marked else None)
            # Audit alternating sides independently while keeping one detail pass per frame.
            detector.crop_count = index
            count_before = detector.crop_count
            detections = detector.detect(frame)
            output.append({"time_s": sample["time_s"], "detail_pass": detector.crop_count > count_before,
                           "detections": [{"label": row["raw_label"], "score": row["confidence"], "box": row["box"]}
                                          for row in detections if row["confidence"] >= confidence],
                           "targets": check_targets(detections, sample, frame.shape, confidence)})
    finally:
        capture.release()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--references", type=Path, help="Audit reference frames instead of paced replay")
    parser.add_argument("--profile", choices=PRESETS)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--detail-area", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--tiles", type=int, choices=(1, 2), default=1)
    parser.add_argument("--detail-scan", choices=DETAIL_SCANS, default="legacy")
    parser.add_argument("--full-size", type=int)
    parser.add_argument("--night-weights")
    parser.add_argument("--night-mode", choices=("auto", "infrared", "off"))
    parser.add_argument("--boundary", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--boundary-group", choices=("livestock", "wild_animal"), default="livestock")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["logging"]["out_dir"] = str(args.output.resolve().parent)
    cfg["detector"].update(weights=args.weights, threads=2)
    if args.profile:
        apply_preset(cfg, args.profile)
    settings = cfg["live"]
    settings["night_review_weights"] = args.night_weights
    if args.night_mode:
        settings["night_review_mode"] = args.night_mode
    if args.full_size:
        settings["image_size"] = args.full_size
    if args.detail_area:
        settings.update(detail_zone=vars(WatchZone(*args.detail_area)), detail_tiles=args.tiles,
                        detail_scan=args.detail_scan, crop_mode="fixed")
    elif not args.profile:
        settings["crop_mode"] = "off"
    if args.boundary:
        points = Boundary.from_zone(WatchZone(*args.boundary)).points
        settings.update(boundary_mode="polygon", boundary_points=points, boundary_groups=[args.boundary_group])
        settings["alert_statuses"] = [*settings["alert_statuses"], EXIT]
    cv2.setNumThreads(1)
    if args.references:
        result = audit(args.video, cfg, json.loads(args.references.read_text())["review"])
    else:
        result = replay(args.video, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"video": args.video.name, "weights": Path(args.weights).name,
                                       "profile": args.profile, "settings": settings, "result": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
