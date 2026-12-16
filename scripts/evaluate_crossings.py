"""Replay full sessions through the live worker and score labeled animal exits."""

import argparse
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
import sys

import cv2
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_live_profiles import replay  # noqa: E402
from scripts.crossing_experiment import LEGACY_TRACKERS, TRACKER_MODES, run_experiment, session_metadata  # noqa: E402
from scripts.crossing_metrics import aggregate, score_session  # noqa: E402
from scripts.replay_reporting import score_negative  # noqa: E402
from src.boundary import Boundary  # noqa: E402
from src.classes import WILD  # noqa: E402
from src.config import load_config  # noqa: E402
from src.decision import WILDLIFE_STATUSES  # noqa: E402
from src.live import EXIT  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402
from src.scan_budget import SCHEDULES  # noqa: E402
from src.specialist import SPECIALIST_POLICIES  # noqa: E402


def _write(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def summarize_runtime(sessions):
    runs = [session["runtime"] for session in sessions]
    wall = sum(run["wall_seconds"] for run in runs)
    discarded = sum(run["discarded_after_selection"] for run in runs)
    analyzed = sum(run["analyzed"] for run in runs)
    selected = discarded + analyzed
    return {
        "cpu_one_core_pct": round(sum(run["cpu_one_core_pct"] * run["wall_seconds"] for run in runs) / wall, 2)
        if wall else None,
        "sampled_peak_rss_mib": max(run["sampled_peak_rss_mib"] for run in runs),
        "analyzed_frames": analyzed,
        "captured_frames": sum(run["captured"] for run in runs),
        "discarded_after_selection": discarded,
        "selected_frame_discard_pct": round(100 * discarded / selected, 2) if selected else None,
        "wildlife_zone_alerts": sum(session["metrics"].get("wildlife_zone_alerts", 0) for session in sessions),
        "zone_alerts_during_verified_empty": sum(
            session["metrics"].get("zone_alerts_during_verified_empty", 0) for session in sessions),
        **{name: sum(run.get(name, 0) for run in runs) for name in ("scans", "skipped_samples", "cow_rejections")
           if any(name in run for run in runs)},
    }


def _check(reference, file):
    Boundary(reference["boundary"])
    ids = {track["id"] for track in reference["tracks"]}
    if len(ids) != len(reference["tracks"]):
        raise ValueError("Each reference track must have a unique ID.")
    for track in reference["tracks"]:
        keys = track["keyframes"]
        times = [row[0] for row in keys]
        if times != sorted(set(times)) or not all(0 <= t <= reference["duration_s"] for t in times):
            raise ValueError(f"Invalid time order for track {track['id']}.")
        for _, box in keys:
            if box is None:
                continue
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid normalized box for track {track['id']}.")
    for event in reference["events"]:
        if (event["id"] not in ids
                or not 0 <= event["last_inside_s"] < event["first_outside_s"] <= reference["duration_s"]):
            raise ValueError(f"Invalid exit reference in {reference['id']}.")
    score_negative(reference, ())
    if reference.get("sha256") and _digest(file) != reference["sha256"]:
        raise ValueError(f"Video checksum differs from the hand-labeled file for {reference['id']}.")


def run_session(media, reference, weights, other, profile, max_delay, boundary_arming="strict", *,
                variant="baseline", specialist=None, specialist_size=None, specialist_policy="full", zone_alerts=False,
                crop_mode="off", tracker="motion", short_observed_exits=False, ir_fence_weights=None):
    _check(reference, media)
    cfg = load_config()
    cfg["alert_hook"] = {"enabled": False}
    cfg["logging"]["out_dir"] = str(other.resolve())
    cfg["detector"]["weights"] = str(weights.resolve())
    apply_preset(cfg, profile)
    cfg["live"].pop("specialist_weights", None)
    if variant == "specialist":
        cfg["class_map"] = {WILD: ["bear", "deer"]}
    elif variant == "combined":
        cfg["live"].update(specialist_weights=str(specialist.resolve()),
                           specialist_size=specialist_size or cfg["live"]["image_size"],
                           specialist_policy=specialist_policy)
        if ir_fence_weights:
            cfg["live"]["ir_fence_weights"] = str(ir_fence_weights.resolve())
    if variant == "specialist" and specialist_size:
        cfg["live"]["image_size"] = specialist_size
    cfg["live"].update(boundary_mode="polygon", boundary_points=reference["boundary"],
                       boundary_arming=boundary_arming,
                       boundary_groups=reference.get("groups", ["livestock", "wild_animal"]),
                       boundary_short_exit=short_observed_exits,
                       crop_mode=crop_mode, track_association=tracker,
                       alert_statuses=[EXIT, *sorted(WILDLIFE_STATUSES)] if zone_alerts else [EXIT],
                       night_review_weights=None)
    cv2.setNumThreads(1)
    with (other / "tracks.jsonl").open("w", encoding="utf-8") as trace:
        def observe(seconds, shape, detections):
            height, width = shape[:2]
            boxes = [{"track_id": d.get("track_id"),
                        "box": [c / (width if i % 2 == 0 else height) for i, c in enumerate(d["box"])],
                        "label": d["raw_label"], "confidence": round(d["confidence"], 3),
                        "pass": d.get("pass", "full_frame"), "fence": d.get("fence_trace")}
                       for d in detections]
            trace.write(json.dumps({"seconds": round(seconds, 3), "boxes": boxes,
                                    "tracks": [d for d in boxes if d["track_id"] is not None]}) + "\n")

        runtime = replay(media, cfg, sample_observer=observe, timeout=reference["duration_s"] * 1.05 + 60)
    if reference.get("frame_count") and runtime["captured"] != reference["frame_count"]:
        raise RuntimeError(f"Incomplete replay for {reference['id']}: {runtime['captured']} frames.")
    with (other / "tracks.jsonl").open(encoding="utf-8") as trace:
        metrics = score_session(reference, (json.loads(row) for row in trace), runtime["alerts"], max_delay=max_delay)
    empty = reference.get("empty_intervals_seconds", [])
    metrics["verified_empty_seconds"] = round(sum(stop - start for start, stop in empty), 3)
    metrics["alarms_during_verified_empty"] = sum(
        any(start <= alarm["source_seconds"] < stop for start, stop in empty) for alarm in metrics["alarms"])
    if zone_alerts:
        zone_events = [alert for alert in runtime["alerts"] if alert["status"] in WILDLIFE_STATUSES]
        metrics["wildlife_zone_alerts"] = len(zone_events)
        metrics["zone_alerts_during_verified_empty"] = sum(
            any(start <= alert["source_seconds"] < stop for start, stop in empty) for alert in zone_events)
    _write(other / "result.json", {**session_metadata(reference), "metrics": metrics,
                                  "runtime": runtime})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("media", type=Path, help="Directory containing the exact files labeled in the manifest")
    parser.add_argument("--model", action="append", help="NAME=path/to/weights.onnx (repeat for any model)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PRESETS, default="Low power")
    parser.add_argument("--boundary-arming", choices=("strict", "adaptive"), default="strict")
    parser.add_argument("--max-alert-delay", type=float, default=3.0)
    parser.add_argument("--session", action="append", help="Limit to selected session IDs")
    parser.add_argument("--night-specialist", type=Path,
                        help="Compare a bear/deer ONNX model alone and as a supplement to one baseline.")
    parser.add_argument("--specialist-size", type=int, help="Override only the specialist input resolution.")
    parser.add_argument("--ir-fence-weights", type=Path,
                        help="Use a compact ONNX animal detector for small monochrome feeds in fence mode.")
    parser.add_argument("--specialist-policy", choices=SPECIALIST_POLICIES, default="full",
                        help="Combined inference policy. Fence adds guarded follow-up scans near a wildlife boundary.")
    parser.add_argument("--variant", action="append", choices=("baseline", "specialist", "combined"),
                        help="Run only the selected variant type. Repeat for multiple types.")
    parser.add_argument("--zone-alerts", action="store_true", help="Also record watch-zone wildlife alerts.")
    parser.add_argument("--crop-mode", choices=("off", "track"), default="off",
                        help="Compare a light full-frame scan with optional track-directed detail.")
    parser.add_argument("--tracker", action="append", choices=(*TRACKER_MODES, *LEGACY_TRACKERS),
                        help="Replay cached detections with current, iou_only or bytetrack. Repeat to compare. "
                             "ByteTrack requires supervision==0.25.1. Use motion or iou for legacy replay.")
    parser.add_argument("--schedule", choices=SCHEDULES,
                        help="Use the deterministic cached evaluation with the selected auxiliary policy.")
    parser.add_argument("--max-aux-scans-per-hour", type=int,
                        help="Nonnegative rolling-hour cap for optional scans on a single camera replay.")
    parser.add_argument("--primary-cache", type=Path,
                        help="Shared cache directory for primary and scheduled detections.")
    parser.add_argument("--short-observed-exits", action="store_true",
                        help="Compare the opt-in single strong outside observation rule.")
    parser.add_argument("--worker", nargs=2, metavar=("SESSION", "WEIGHTS"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-variant", choices=("baseline", "specialist", "combined"),
                        default="baseline", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    trackers = args.tracker or ["motion"]
    experiment = (args.schedule is not None or args.max_aux_scans_per_hour is not None
                  or args.primary_cache is not None or len(trackers) > 1 or trackers[0] in TRACKER_MODES)
    args.tracker = trackers[0]
    size = args.specialist_size
    if size is not None and (not 32 <= size <= 960 or size % 32):
        parser.error("Use a specialist size from 32 to 960 divisible by 32.")
    if args.ir_fence_weights and (not args.night_specialist or (not experiment and args.specialist_policy != "fence")
                                  or args.ir_fence_weights.suffix.lower() != ".onnx"
                                  or not args.ir_fence_weights.is_file()):
        parser.error("Infrared fence weights require an existing ONNX file and a specialist with fence policy.")
    root = json.loads(args.manifest.read_text(encoding="utf-8"))
    for reference in root["sessions"]:
        fields = (reference["id"], reference["file"])
        if any(not value or Path(value).name != value or "/" in value or "\\" in value
               or value in {".", ".."} for value in fields):
            parser.error("Session IDs and recording names must be plain names without directory components.")
    passed = args.session or [session["id"] for session in root["sessions"]]
    selected = [reference for reference in root["sessions"] if reference["id"] in passed]
    if (not selected or {r["id"] for r in selected} != set(passed)
            or not isfinite(args.max_alert_delay) or args.max_alert_delay <= 0):
        parser.error("Select valid sessions and use a positive maximum alert delay.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if experiment:
            parser.error("Cached experiments run from the main CLI, without --worker.")
        name, weights = args.worker
        reference = next(reference for reference in selected if reference["id"] == name)
        run_session(args.media / reference["file"], reference, Path(weights),
                    args.output, args.profile, args.max_alert_delay, args.boundary_arming,
                    variant=args.worker_variant, specialist=args.night_specialist, specialist_size=size,
                    specialist_policy=args.specialist_policy, zone_alerts=args.zone_alerts,
                    crop_mode=args.crop_mode, tracker=args.tracker, short_observed_exits=args.short_observed_exits,
                    ir_fence_weights=args.ir_fence_weights)
        return
    entries = args.model or []
    if any("=" not in entry for entry in entries):
        parser.error("Use NAME=path/to/weights.onnx for each model.")
    variants = dict(entry.split("=", 1) for entry in entries)
    if len(variants) != len(entries):
        parser.error("Each model name must be unique.")
    if not variants or any(not name or Path(name).name != name or name in {".", ".."} or not Path(weights).is_file()
                           for name, weights in variants.items()):
        parser.error("Supply one or more model names and existing weight files.")
    if args.night_specialist and (len(variants) != 1 or not args.night_specialist.is_file()
                                  or args.night_specialist.suffix.lower() != ".onnx"):
        parser.error("Supply exactly one baseline and an existing bear/deer specialist ONNX file.")
    if experiment:
        args.tracker = list(dict.fromkeys(LEGACY_TRACKERS.get(tracker, tracker) for tracker in trackers))
        args.schedule = args.schedule or "coco_only"
        cap = args.max_aux_scans_per_hour
        if cap is not None and cap < 0:
            parser.error("--max-aux-scans-per-hour must be zero or greater.")
        if args.schedule != "coco_only" and cap is None:
            parser.error("Specify --max-aux-scans-per-hour for an auxiliary schedule.")
        if args.schedule != "coco_only" and cap and not args.night_specialist:
            parser.error("Supply --night-specialist for an auxiliary schedule with a positive scan budget.")
        if args.variant or args.crop_mode != "off" or args.zone_alerts:
            parser.error("Cached crossing experiments score fence exits; omit --variant, --zone-alerts and legacy crops.")
        if args.specialist_policy not in {"full", "fence"}:
            parser.error("Cached crossing experiments use the same fence specialist for both auxiliary schedules.")
        if len(variants) != 1 or Path(next(iter(variants.values()))).suffix.lower() != ".onnx":
            parser.error("Cached crossing experiments require one YOLOv8n COCO ONNX model.")
        args.max_aux_scans_per_hour = cap or 0
        try:
            run_experiment(args, selected, next(iter(variants.items())), _check)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    modes = {name: "baseline" for name in variants}
    if args.night_specialist:
        name, baseline = next(iter(variants.items()))
        variants.update({name + "-specialist": str(args.night_specialist), name + "-combined": baseline})
        modes.update({name + "-specialist": "specialist", name + "-combined": "combined"})
    if args.variant:
        if not set(args.variant) <= set(modes.values()):
            parser.error("The specialist and combined variants require --night-specialist.")
        variants = {name: weights for name, weights in variants.items() if modes[name] in args.variant}
    results = {name: [] for name in variants}
    for reference in selected:
        for name, weights in variants.items():
            target = args.output / name / reference["id"]
            print(f"{reference['id']} · {name} · {reference['duration_s']} s", flush=True)
            extras = ["--zone-alerts"] if args.zone_alerts else []
            if args.short_observed_exits:
                extras.append("--short-observed-exits")
            if modes[name] == "combined":
                extras += ["--night-specialist", str(args.night_specialist), "--specialist-policy", args.specialist_policy]
                if args.ir_fence_weights:
                    extras += ["--ir-fence-weights", str(args.ir_fence_weights)]
            if size and modes[name] != "baseline":
                extras += ["--specialist-size", str(size)]
            subprocess.run(
                [sys.executable, __file__, str(args.manifest), str(args.media), "--output", str(target),
                 "--profile", args.profile, "--max-alert-delay", str(args.max_alert_delay),
                 "--boundary-arming", args.boundary_arming, "--crop-mode", args.crop_mode, "--tracker", args.tracker,
                 "--worker-variant", modes[name], "--worker", reference["id"], weights, *extras], check=True,
            )
            results[name].append(json.loads((target / "result.json").read_text(encoding="utf-8")))
    _write(args.output / "summary.json", {
        "host": {"platform": platform.platform(), "cpu": platform.processor(),
                 "ram_mib": round(psutil.virtual_memory().total / 2**20)},
        "profile": args.profile, "boundary_arming": args.boundary_arming, "max_alert_delay_s": args.max_alert_delay,
        "crop_mode": args.crop_mode, "tracker": args.tracker, "short_observed_exits": args.short_observed_exits,
        "zone_alerts": args.zone_alerts, "specialist_size": size, "specialist_policy": args.specialist_policy,
        "ir_fence_sha256": _digest(args.ir_fence_weights) if args.ir_fence_weights else None,
        "models": {name: {"weights_sha256": _digest(Path(variants[name])),
                          **({"supplement_sha256": _digest(args.night_specialist)} if modes[name] == "combined" else {}),
                          "metrics": aggregate([row["metrics"] for row in rows]),
                          "runtime_summary": summarize_runtime(rows), "sessions": rows}
                   for name, rows in results.items()},
    })


if __name__ == "__main__":
    main()
