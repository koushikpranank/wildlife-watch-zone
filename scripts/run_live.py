"""Run wildlife monitoring on a webcam, authorized RTSP stream, or paced replay."""

import argparse
import os
import sys
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import apply_model_profile, load_config  # noqa: E402
from src.live import LiveSession  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--webcam", type=int, metavar="INDEX")
    inputs.add_argument("--rtsp-env", metavar="VARIABLE", help="Environment variable containing an authorized RTSP URL")
    inputs.add_argument("--replay", type=Path, metavar="FILE")
    parser.add_argument("--seconds", type=float, help="Optional maximum session duration")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=PRESETS, help="Apply a low-resource live preset")
    parser.add_argument("--model-profile", help="Select COCO or a named model from the configuration")
    args = parser.parse_args()
    try:
        if args.seconds is not None and args.seconds <= 0:
            raise ValueError("The session duration must be positive.")
        if args.webcam is not None:
            source = VideoSource.webcam(args.webcam)
        elif args.rtsp_env is not None:
            source = VideoSource.rtsp(os.environ.get(args.rtsp_env, ""))
        else:
            source = VideoSource.replay(args.replay)
        cfg = load_config(args.config)
        if args.profile:
            apply_preset(cfg, args.profile)
        if args.model_profile:
            apply_model_profile(cfg, args.model_profile)
        session = LiveSession(source, cfg, render_preview=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    session.start()
    started = monotonic()
    previous_state = None
    seen_alerts = set()
    try:
        while session.running():
            snapshot = session.snapshot()
            if snapshot["state"] != previous_state:
                print(f"{snapshot['source']} — {snapshot['state']}", flush=True)
                previous_state = snapshot["state"]
            for row in reversed(snapshot["alerts"]):
                if row["event_id"] not in seen_alerts:
                    seen_alerts.add(row["event_id"])
                    print(f"{row['timestamp_utc']} {row['status']} — {row['reason']}", flush=True)
            if args.seconds is not None and monotonic() - started >= args.seconds:
                break
            sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        session.thread.join(timeout=session.settings["timeout_ms"] / 1000 + 5)
    snapshot = session.snapshot()
    print(f"{snapshot['state']} — {snapshot['analyzed']} analyzed frames, {snapshot['alert_count']} alerts")
    if snapshot["alert_count"]:
        print(f"Alert CSV and evidence: {session.output}")
    return int(snapshot["state"] == "ERROR" or not snapshot["analyzed"])


if __name__ == "__main__":
    raise SystemExit(main())
