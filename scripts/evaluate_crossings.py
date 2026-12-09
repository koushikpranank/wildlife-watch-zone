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

from compare_live_profiles import replay  # noqa: E402
from crossing_metrics import aggregate, score_session  # noqa: E402
from src.boundary import Boundary  # noqa: E402
from src.config import load_config  # noqa: E402
from src.live import EXIT  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402


def _write(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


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
    previous = 0.0
    for start, stop in reference.get("empty_intervals_seconds", []):
        if not previous <= start < stop <= reference["duration_s"]:
            raise ValueError(f"Invalid or overlapping empty intervals in {reference['id']}.")
        previous = stop
    if reference.get("sha256") and _digest(file) != reference["sha256"]:
        raise ValueError(f"Video checksum differs from the hand-labeled file for {reference['id']}.")


def run_session(media, reference, weights, other, profile, max_delay, boundary_arming="strict"):
    _check(reference, media)
    cfg = load_config()
    cfg["alert_hook"] = {"enabled": False}
    cfg["logging"]["out_dir"] = str(other.resolve())
    cfg["detector"]["weights"] = str(weights.resolve())
    apply_preset(cfg, profile)
    cfg["live"].update(boundary_mode="polygon", boundary_points=reference["boundary"],
                       boundary_arming=boundary_arming,
                       boundary_groups=reference.get("groups", ["livestock", "wild_animal"]),
                       crop_mode="off", alert_statuses=[EXIT], night_review_weights=None)
    cv2.setNumThreads(1)
    with (other / "tracks.jsonl").open("w", encoding="utf-8") as trace:
        def observe(seconds, shape, detections):
            height, width = shape[:2]
            tracked = [{"track_id": d["track_id"],
                        "box": [c / (width if i % 2 == 0 else height) for i, c in enumerate(d["box"])],
                        "label": d["raw_label"], "confidence": round(d["confidence"], 3)}
                       for d in detections if "track_id" in d]
            trace.write(json.dumps({"seconds": round(seconds, 3), "tracks": tracked}) + "\n")

        runtime = replay(media, cfg, sample_observer=observe, timeout=reference["duration_s"] * 1.05 + 60)
    if reference.get("frame_count") and runtime["captured"] != reference["frame_count"]:
        raise RuntimeError(f"Incomplete replay for {reference['id']}: {runtime['captured']} frames.")
    with (other / "tracks.jsonl").open(encoding="utf-8") as trace:
        metrics = score_session(reference, (json.loads(row) for row in trace), runtime["alerts"], max_delay=max_delay)
    empty = reference.get("empty_intervals_seconds", [])
    metrics["verified_empty_seconds"] = round(sum(stop - start for start, stop in empty), 3)
    metrics["alarms_during_verified_empty"] = sum(
        any(start <= alarm["source_seconds"] < stop for start, stop in empty) for alarm in metrics["alarms"])
    _write(other / "result.json", {"session": reference["id"], "site": reference["site"], "metrics": metrics,
                                  "runtime": runtime})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("media", type=Path, help="Directory containing the exact files labeled in the manifest")
    parser.add_argument("--model", action="append", help="NAME=path/to/weights.onnx (repeat for any model)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PRESETS, default="Low power")
    parser.add_argument("--boundary-arming", choices=("strict", "adaptive"), default="strict")
    parser.add_argument("--max-alert-delay", type=float, default=3.0)
    parser.add_argument("--session", action="append", help="Limit to selected session IDs")
    parser.add_argument("--worker", nargs=2, metavar=("SESSION", "WEIGHTS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = json.loads(args.manifest.read_text(encoding="utf-8"))
    passed = args.session or [session["id"] for session in root["sessions"]]
    selected = [reference for reference in root["sessions"] if reference["id"] in passed]
    if (not selected or {r["id"] for r in selected} != set(passed)
            or not isfinite(args.max_alert_delay) or args.max_alert_delay <= 0):
        parser.error("Select valid sessions and use a positive maximum alert delay.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        name, weights = args.worker
        reference = next(reference for reference in selected if reference["id"] == name)
        run_session(args.media / reference["file"], reference, Path(weights),
                    args.output, args.profile, args.max_alert_delay, args.boundary_arming)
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
    results = {name: [] for name in variants}
    for reference in selected:
        for name, weights in variants.items():
            target = args.output / name / reference["id"]
            print(f"{reference['id']} · {name} · {reference['duration_s']} s", flush=True)
            subprocess.run(
                [sys.executable, __file__, str(args.manifest), str(args.media), "--output", str(target),
                 "--profile", args.profile, "--max-alert-delay", str(args.max_alert_delay),
                 "--boundary-arming", args.boundary_arming,
                 "--worker", reference["id"], weights], check=True,
            )
            results[name].append(json.loads((target / "result.json").read_text(encoding="utf-8")))
    _write(args.output / "summary.json", {
        "host": {"platform": platform.platform(), "cpu": platform.processor(),
                 "ram_mib": round(psutil.virtual_memory().total / 2**20)},
        "profile": args.profile, "boundary_arming": args.boundary_arming, "max_alert_delay_s": args.max_alert_delay,
        "models": {name: {"weights_sha256": _digest(Path(variants[name])),
                          "metrics": aggregate([row["metrics"] for row in rows]), "sessions": rows}
                   for name, rows in results.items()},
    })


if __name__ == "__main__":
    main()
