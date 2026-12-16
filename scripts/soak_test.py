"""Loop known-empty and mixed recordings through the live worker to measure sustained load."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.replay_reporting import negative_report  # noqa: E402
from src.config import apply_model_profile, load_config  # noqa: E402
from src.headless import monitor  # noqa: E402
from src.live import EXTERNAL_ALERT_TYPES  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402


def alarm_rates(summary, empty_count):
    exposures = summary["playlist_exposure_seconds"]
    empty_seconds = sum(seconds for index, seconds in exposures.items() if int(index) < empty_count)
    false_alarms = 0
    mixed_alarms = 0
    with Path(summary["alert_csv"]).open(newline="", encoding="utf-8") as log:
        for row in csv.DictReader(log):
            if row["status"] not in EXTERNAL_ALERT_TYPES or row["clip_index"] == "":
                continue
            if int(row["clip_index"]) < empty_count:
                false_alarms += 1
            else:
                mixed_alarms += 1
    return {
        "empty_camera_hours": round(empty_seconds / 3600, 6),
        "mixed_camera_hours": round((sum(exposures.values()) - empty_seconds) / 3600, 6),
        "false_alarms_in_empty_footage": false_alarms,
        "false_alarms_per_empty_camera_hour": round(3600 * false_alarms / empty_seconds, 2) if empty_seconds else None,
        "mixed_alarms_unscored": mixed_alarms,
        **negative_report(empty_seconds, false_alarms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", type=Path, action="append", required=True, help="Known-empty recording, repeatable")
    parser.add_argument("--mixed", type=Path, action="append", required=True, help="Mixed event recording, repeatable")
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--profile", choices=PRESETS, default="Low power")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-profile")
    parser.add_argument("--output", type=Path, default=Path("outputs/soak"))
    args = parser.parse_args()
    if any(not isfinite(value) or value <= 0 for value in (args.minutes, args.interval)):
        parser.error("Minutes and logging interval must be positive.")
    try:
        source = VideoSource.playlist([*args.empty, *args.mixed])
        cfg = load_config(args.config)
        apply_preset(cfg, args.profile)
        if args.model_profile:
            apply_model_profile(cfg, args.model_profile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    cfg["alert_hook"] = {"enabled": False}
    output = args.output.resolve() / uuid4().hex[:12]
    summary = monitor(source, cfg, output, seconds=args.minutes * 60, interval=args.interval, after_capture=True)
    summary.update(alarm_rates(summary, len(args.empty)))
    summary["evaluation_scope"] = "looped_soak"
    summary["negative_alert_scope"] = "all_external_alert_types"
    summary["requested_minutes"] = args.minutes
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Soak report: {output / 'summary.json'}")
    return int(summary["state"] == "ERROR" or not summary["worker_stopped"] or not summary["analyzed"])


if __name__ == "__main__":
    raise SystemExit(main())
