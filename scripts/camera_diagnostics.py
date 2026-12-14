"""Measure a camera or recording with the production CPU worker."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import sys

import cv2
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import apply_model_profile, load_config  # noqa: E402
from src.headless import monitor  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--webcam", type=int)
    source.add_argument("--rtsp-env", help="Environment variable containing the authorized stream URL")
    source.add_argument("--replay", type=Path)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--profile", choices=PRESETS, default="Low power")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-profile")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Use a positive measurement duration.")
    try:
        cfg = load_config(args.config)
        apply_preset(cfg, args.profile)
        if args.model_profile:
            apply_model_profile(cfg, args.model_profile)
        cfg["alert_hook"] = {"enabled": False}
        if args.webcam is not None:
            camera = VideoSource.webcam(args.webcam)
        elif args.rtsp_env:
            camera = VideoSource.rtsp(os.environ.get(args.rtsp_env, ""))
        else:
            camera = VideoSource.replay(args.replay)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    result = monitor(camera, cfg, args.output, seconds=args.seconds, after_capture=True)
    elapsed = result["measurement_seconds"]
    result.update(
        host={"os": platform.platform(), "architecture": platform.machine(),
              "cpu": platform.processor(), "logical_cores": psutil.cpu_count(),
              "ram_mib": round(psutil.virtual_memory().total / 2**20),
              "python": platform.python_version(), "opencv": cv2.__version__},
        profile=args.profile, camera_connected=bool(result["captured"]),
        observed_capture_fps=round(result["captured"] / elapsed, 3) if elapsed else None,
    )
    (args.output / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return int(not result["analyzed"] or not result["worker_stopped"] or result["state"] == "ERROR")


if __name__ == "__main__":
    raise SystemExit(main())
