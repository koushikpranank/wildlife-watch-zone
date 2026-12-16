"""Benchmark the three scan schedules at normal speed on a Windows or Linux CPU.

Run from the repository root. The dataset directory contains
manifests/tuning.json, manifests/holdout.json, and the relative media and
annotation files accepted by validate_dataset_split.py. Each holdout session
needs one lighting mode and a normalized fence polygon. Put these on the
session or its annotation. To score exits, also include the evaluator's
hand-labeled tracks with keyframes.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from math import ceil, isfinite
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.replay_reporting import combine_negative_reports, delay_percentiles  # noqa: E402
from scripts.validate_dataset_split import read_json, read_manifest, validate_splits  # noqa: E402
from scripts.windows_benchmark_replay import LATENCIES, run_worker  # noqa: E402
from scripts.windows_benchmark_resources import host_metadata  # noqa: E402
from src.live_profiles import PRESETS  # noqa: E402
from src.scan_budget import SCHEDULES  # noqa: E402


HOST_FIELDS = ("os", "cpu_model", "architecture", "logical_core_count", "total_ram_mb", "python_version")
RUN_FIELDS = ("run_mode", "execution_provider", "ort_intra_op_threads", "target_sampling_fps")
VIDEO_FIELDS = ("input_resolution", "video_codec", "source_fps", "expected_frame_count", "replay_frame_limit")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _clip(root, session, record):
    label = session.location
    annotation_path = root / record["annotation"] if "annotation" in record else None
    annotation = read_json(annotation_path, str(annotation_path)) if annotation_path else record
    events = annotation["events"]
    modes = {event["lighting_mode"] for event in events}
    modes.update(source["lighting_mode"] for source in (record, annotation) if "lighting_mode" in source)
    if len(modes) != 1 or not modes <= {"day", "ir"}:
        raise ValueError(f"{label}: specify one consistent lighting_mode (day or ir) for the full clip.")
    boundary = record.get("boundary", annotation.get("boundary"))
    if (not isinstance(boundary, list) or len(boundary) < 3
            or any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                   any(type(point) not in (int, float) or not 0 <= point <= 1 for point in pair)
                   for pair in boundary)):
        raise ValueError(f"{label}: provide a normalized fence polygon as boundary.")
    count = record.get("frame_count", annotation.get("frame_count"))
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError(f"{label}: frame_count must be a positive integer.")
    tracks = record.get("tracks", annotation.get("tracks"))
    reference = None
    positive = [event for event in events if not event["is_negative_only"]]
    negative = {"id": session.clip_id, "is_negative_only": bool(events and not positive),
                "empty_intervals_seconds": record.get("empty_intervals_seconds",
                                                      annotation.get("empty_intervals_seconds", []))}
    labeled_exits = [{"id": str(event["track_id"]), "first_outside_s": event["crossing_timestamp"],
                      **({"last_inside_s": event["last_inside_s"]} if "last_inside_s" in event else {})}
                     for event in positive]
    if tracks is not None:
        if not isinstance(tracks, list) or any(not isinstance(track, dict) or
                                              "id" not in track or "keyframes" not in track for track in tracks):
            raise ValueError(f"{label}: tracks must be a list of evaluator tracks with IDs and keyframes.")
        identities = {str(track["id"]) for track in tracks}
        if len(identities) != len(tracks) or any(str(event["track_id"]) not in identities for event in positive):
            raise ValueError(f"{label}: crossing track IDs must match unique labeled tracks.")
        reference = {"boundary": boundary, "tracks": [{**track, "id": str(track["id"])} for track in tracks],
                     "events": labeled_exits, **negative}
        for field in ("max_gap_seconds", "conditions"):
            if field in record or field in annotation:
                reference[field] = record.get(field, annotation.get(field))
    elif negative["is_negative_only"]:
        # Explicit negative-only labels supply a false-alert denominator without a track trace.
        reference = {"boundary": boundary, "tracks": [], "events": [], **negative}
    return {"clip_id": session.clip_id, "camera_site_id": session.site, "lighting_mode": modes.pop(),
            "file": record["file"], "path": str(session.media), "source_clip_id": session.source,
            "boundary": boundary, **({"frame_count": count} if count is not None else {}),
            **({"groups": record["groups"]} if "groups" in record else {}),
            "expected_sha256": record.get("sha256"), "reference": reference,
            "negative_reference": {**negative, "events": labeled_exits},
            "scope": record.get("scope", annotation.get("scope")),
            "annotation_sha256": sha256(annotation_path) if annotation_path else None}


def read_holdout(root):
    tuning = list(read_manifest(root, "tuning"))
    holdout = list(read_manifest(root, "holdout"))
    validate_splits(tuning + holdout)
    manifest = read_json(root / "manifests/holdout.json", "holdout manifest")
    if not holdout:
        raise ValueError("manifests/holdout.json contains no test clips.")
    site_spellings: dict[str, str] = {}
    clips = []
    for session, record in zip(holdout, manifest["sessions"], strict=True):
        clip = _clip(root, session, record)
        clip["camera_site_id"] = site_spellings.setdefault(session.site.casefold(), session.site)
        clip["dataset_scope"] = manifest.get("scope")
        clips.append(clip)
    return clips


def percentile_ms(histogram, fraction):
    rank = ceil(sum(histogram.values()) * fraction)
    if rank == 0:
        return None
    for bucket, count in sorted(histogram.items()):
        rank -= count
        if rank <= 0:
            return bucket
    return None


def _summarize(rows):
    def sum_key(key):
        return sum(row[key] for row in rows)

    selected = sum_key("selected_frames")
    timed = [row for row in rows if row["replay_wall_seconds"] > 0]
    wall = sum(row["replay_wall_seconds"] for row in timed)
    peak_cpu = max((row["peak_process_cpu_pct"] for row in timed if row["peak_process_cpu_pct"] is not None),
                   default=None)
    summary = {key: sum_key(key) for key in
               ("decoded_frames", "selected_frames", "analyzed_frames", "dropped_frames", "skipped_by_sampling",
                "aux_scans_used", "exit_alert_count", "camera_seconds")}
    summary.update(
        completed_trials=len(rows), camera_hours=round(summary["camera_seconds"] / 3600, 6),
        mean_process_cpu_pct=round(100 * sum(row["process_cpu_seconds"] for row in timed) / wall, 2) if wall else None,
        peak_process_cpu_pct=round(peak_cpu, 2) if peak_cpu is not None else None,
        peak_rss_mb=max((round(row["peak_rss_mb"], 2) for row in rows if row["peak_rss_mb"] is not None), default=None),
        dropped_frame_rate_pct=round(100 * summary["dropped_frames"] / selected, 2) if selected else None,
    )
    for metric in LATENCIES:
        pooled: Counter[int] = Counter()
        for row in rows:
            pooled.update({int(bucket): count for bucket, count in row["latency_histograms_ms"][metric].items()})
        for quantile, fraction in (("median", 0.5), ("p95", 0.95)):
            summary[f"{metric}_{quantile}_ms"] = percentile_ms(pooled, fraction)
    scored = [row for row in rows if row["accuracy"] is not None]
    exposure = sum(row["camera_seconds"] for row in scored)
    summary["scored_trials"] = len(scored)
    for key in ("matched_exits", "missed_exits", "false_alerts", "fence_id_switches"):
        summary[key] = sum(row["accuracy"][key] for row in scored) if scored else None
    summary["scored_camera_hours"] = round(exposure / 3600, 6)
    summary["false_alerts_per_scored_camera_hour"] = round(3600 * summary["false_alerts"] / exposure, 3) if exposure else None
    delays = delay_percentiles(delay for row in scored for delay in row["accuracy"].get("matched_exit_delays_ms", ()))
    summary.update(matched_exit_delay_median_ms=delays["latency_median_ms"],
                   matched_exit_delay_p95_ms=delays["latency_p95_ms"], **combine_negative_reports(rows))
    return summary


def write_reports(output, metadata, trials):
    groups = defaultdict(list)
    for trial in trials:
        schedule, site, lighting = (trial[key] for key in ("schedule", "camera_site_id", "lighting_mode"))
        groups[schedule, site, lighting].append(trial)
        groups[schedule, None, None].append(trial)
    summary = []
    for (schedule, site, lighting), members in groups.items():
        ok = [row for row in members if row["status"] == "ok"]
        summary.append({"schedule": schedule, "camera_site_id": site, "lighting_mode": lighting,
                        "group": "all" if site is None else "site_lighting",
                        "attempted_trials": len(members), **_summarize(ok)})

    output.mkdir(parents=True, exist_ok=True)
    json_report = output / "results_windows.json"
    json_report.write_text(json.dumps({**metadata, "trials": trials, "summary": summary},
                                      indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ("schedule", "camera_site_id", "lighting_mode", "group", "clip_id", "source_clip_id",
              "scope", "dataset_scope", "status", "attempted_trials",
              *HOST_FIELDS, *RUN_FIELDS, *VIDEO_FIELDS,
              *tuple(_summarize([])))
    common = {**metadata.get("host", {}), **{key: metadata.get("settings", {}).get(key) for key in RUN_FIELDS},
              "run_mode": metadata.get("run_mode")}
    with (output / "summary_windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        rows = [{**trial, "group": "clip"} for trial in trials]
        for row in (*rows, *summary):
            values = {key: row.get(key, common.get(key)) for key in fields}
            if values["input_resolution"]:
                values["input_resolution"] = "x".join(map(str, values["input_resolution"]))
            # Dataset labels are plain text when opened in a spreadsheet.
            for key in ("clip_id", "camera_site_id", "source_clip_id", "scope", "dataset_scope", "video_codec"):
                value = values[key]
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    values[key] = "'" + value
            writer.writerow(values)


def _run_trial(clip, settings, schedule, work):
    request, response = work / "request.json", work / "response.json"
    response.unlink(missing_ok=True)
    request.write_text(json.dumps({"clip": clip, "settings": settings, "schedule": schedule}), encoding="utf-8")
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(request), str(response)],
                               check=False)
    trial = {key: clip[key] for key in ("clip_id", "file", "source_clip_id", "camera_site_id", "lighting_mode", "sha256",
                                       "annotation_sha256", "scope", "dataset_scope")}
    result = (read_json(response, "worker response") if response.exists() else
              {"status": "error", "error": f"Worker exited with code {completed.returncode}."})
    trial.update(schedule=schedule, **result, worker_exit_code=completed.returncode)
    if trial["status"] == "ok":
        trial.update(_summarize([trial]))
    return trial


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path(os.environ.get("WATCH_ZONE_BENCHMARK_DATASET") or "."),
                        help="Split manifest and media root, or WATCH_ZONE_BENCHMARK_DATASET.")
    parser.add_argument("--weights", type=Path, help="Local dynamic YOLOv8n COCO ONNX export, or WATCH_ZONE_WEIGHTS.")
    parser.add_argument("--aux-weights", type=Path, help="Local dynamic bear/deer ONNX export for auxiliary schedules.")
    parser.add_argument("--max-aux-scans-per-hour", type=int, help="Frozen rolling scan cap. Zero disables auxiliary calls.")
    parser.add_argument("--specialist-size", type=int, help="Auxiliary image size. Defaults to the primary input size.")
    parser.add_argument("--schedule", choices=SCHEDULES, action="append", help="Repeat to select schedules. Default: all.")
    parser.add_argument("--profile", choices=PRESETS, default="Low power")
    parser.add_argument("--boundary-arming", choices=("strict", "adaptive"), default="strict")
    parser.add_argument("--max-alert-delay", type=float, default=3.0, help="Matching window in video seconds.")
    parser.add_argument("--ort-threads", type=int, default=1, help="Intra-op threads per CPU ONNX session.")
    parser.add_argument("--max-memory-mb", type=float, help="Abort if sampled process RSS exceeds this limit (decimal MB).")
    parser.add_argument("--telemetry-interval-ms", type=int, default=100, help="Resource sampling interval in milliseconds.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Directory for the JSON and CSV reports.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the plan, or write smoke reports when both limits are supplied.")
    parser.add_argument("--max-clips", type=int, help="Maximum clips to replay in a bounded dry run.")
    parser.add_argument("--max-frames", type=int, help="Maximum source frames to decode per clip in a bounded dry run.")
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.worker:
        request, response = args.worker
        return run_worker(read_json(request, "worker input"), response)
    if args.ort_threads < 1 or args.telemetry_interval_ms < 1:
        parser.error("Thread count and telemetry interval must be positive.")
    if any(not isfinite(x) or x <= 0 for x in (args.max_alert_delay, args.max_memory_mb)
           if x is not None):
        parser.error("Alert delay and memory limit must be positive and finite.")
    if args.specialist_size is not None and (not 32 <= args.specialist_size <= 960 or args.specialist_size % 32):
        parser.error("Use an auxiliary image size from 32 to 960 divisible by 32.")
    if args.max_aux_scans_per_hour is not None and args.max_aux_scans_per_hour < 0:
        parser.error("Scan cap must be zero or greater.")
    smoke = args.max_clips is not None or args.max_frames is not None
    if smoke and (not args.dry_run or not args.max_clips or args.max_clips < 1
                  or not args.max_frames or args.max_frames < 1):
        parser.error("A bounded dry run requires --dry-run and positive --max-clips and --max-frames.")
    if smoke and args.max_aux_scans_per_hour is None:
        args.max_aux_scans_per_hour = 0

    root = args.dataset.resolve()
    manifest = root / "manifests/holdout.json"
    schedules = list(dict.fromkeys(args.schedule or SCHEDULES))
    weights = args.weights or os.environ.get("WATCH_ZONE_WEIGHTS")
    settings = {"weights": str(Path(weights).resolve()) if weights else None,
                "aux_weights": str(args.aux_weights.resolve()) if args.aux_weights else None,
                "max_clips": args.max_clips, "max_frames": args.max_frames,
                "max_aux_scans_per_hour": args.max_aux_scans_per_hour, "specialist_size": args.specialist_size,
                "ort_intra_op_threads": args.ort_threads, "max_memory_mb": args.max_memory_mb,
                "telemetry_interval_ms": args.telemetry_interval_ms, "profile": args.profile,
                "target_sampling_fps": PRESETS[args.profile]["sample_fps"], "primary_detector_input_px": 416,
                "boundary_arming": args.boundary_arming, "max_alert_delay": args.max_alert_delay,
                "execution_provider": "CPUExecutionProvider"}
    run_mode = "smoke" if smoke else "plan" if args.dry_run else "benchmark"
    plan = {"manifest": str(manifest), "settings": settings, "schedules": schedules, "run_mode": run_mode,
            "host": host_metadata(), "output": str(args.output.resolve())}
    try:
        clips = read_holdout(root) if manifest.is_file() or run_mode != "plan" else []
        if run_mode == "plan":
            print(json.dumps({**plan, "status": "validated" if clips else "holdout_manifest_missing",
                              "clip_count": len(clips), "trial_count": len(clips) * len(schedules)}, indent=2))
            return 0
        if smoke:
            clips = clips[:args.max_clips]
        if not settings["weights"]:
            raise ValueError("Supply --weights with a local COCO ONNX export.")
        if any(mode != "coco_only" for mode in schedules):
            if args.max_aux_scans_per_hour is None:
                raise ValueError("Set --max-aux-scans-per-hour explicitly for the auxiliary schedules.")
            if args.max_aux_scans_per_hour and not args.aux_weights:
                raise ValueError("A positive auxiliary scan cap requires --aux-weights.")
        weight_hashes = {}
        for key in ("weights", "aux_weights"):
            if settings[key]:
                path = Path(settings[key])
                if path.suffix.lower() != ".onnx" or not path.is_file():
                    raise ValueError(f"Expected a local ONNX export for {key}: {path}")
                weight_hashes[key] = sha256(path)
        for clip in clips:
            clip["sha256"] = sha256(Path(clip["path"]))
            if clip["expected_sha256"] and clip["sha256"] != clip["expected_sha256"]:
                raise ValueError(f"{clip['clip_id']}: SHA-256 mismatch for {clip['file']}.")
        revision = None
        try:
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                 capture_output=True, text=True, check=False)
            if git.returncode == 0:
                revision = git.stdout.strip()
        except OSError:
            pass
        metadata = {**plan, "manifest_sha256": sha256(manifest),
                    "tuning_manifest_sha256": sha256(root / "manifests/tuning.json"),
                    "weight_sha256": weight_hashes, "command_args": sys.argv[1:] if argv is None else argv,
                    "git_head": revision,
                    "measurement": {
                        "cpu": "process CPU relative to a single logical core over paced replay",
                        "rss": "sampled process RSS in decimal MB, including model startup",
                        "dropped_frame_rate": "overwritten selected frames / selected frames",
                        "normal_speed_replay_latency": "decoded frame published to detection/tracking result",
                        "simulated_live_capture_delay": "scheduled source time to decoded frame publication",
                        "simulated_live_end_to_end": "scheduled source time to detection/tracking result",
                        "source_clock": "decoded frame index divided by nominal source FPS",
                        "accuracy": "source-time matched exits when annotation supports scoring",
                        "negative_exposure": "verified empty intervals or verified negative-only full clips; exit alerts only",
                        "zero_alert_bound": "one-sided 95% Poisson upper bound over verified negative camera-hours",
                        "auxiliary_budget": "equal deadlines on the source sampling grid; dropped frames can skip calls",
                        "aggregation": "pooled frame histograms with nearest-rank percentiles, "
                                       "weighted CPU mean, and maximum resource peaks",
                    }}
        trials = []
        with TemporaryDirectory(prefix="wwz-cpu-benchmark-") as work:
            for clip in clips:
                for schedule in schedules:
                    print(f"{clip['clip_id']} | {schedule}", flush=True)
                    result = _run_trial(clip, settings, schedule, Path(work))
                    trials.append(result)
                    if result["status"] != "ok":
                        write_reports(args.output, {**metadata, "status": "incomplete"}, trials)
                        print(result.get("error", f"Memory guard hit at {result.get('guard_rss_mb')} MB."), file=sys.stderr)
                        return 1
        write_reports(args.output, {**metadata, "status": "complete"}, trials)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Reports saved to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
