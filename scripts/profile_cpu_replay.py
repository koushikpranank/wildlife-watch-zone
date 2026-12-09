"""Measure offline detector and pipeline timings on a recorded clip."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
import ultralytics

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.pipeline import process_video  # noqa: E402


def sample_video(path, sample_fps):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(source_fps / sample_fps))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                frames.append(frame)
            frame_index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError("The clip has no decodable frames.")
    return frames, source_fps


def profile_detector(cfg, image_size, frames, repeats):
    detector = Detector(cfg, image_size=image_size)
    for _ in range(5):
        detector.detect(frames[0])
    elapsed_ms = []
    for _ in range(repeats):
        for frame in frames:
            start = perf_counter()
            detector.detect(frame)
            elapsed_ms.append((perf_counter() - start) * 1000)
    return {
        "image_size": image_size,
        "timed_calls": len(elapsed_ms),
        "p50_ms": round(float(np.percentile(elapsed_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(elapsed_ms, 95)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Short video file to replay offline")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, default=[320, 416, 640])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1 or any(size < 32 or size % 32 for size in args.sizes):
        parser.error("Repeats and threads must be positive and image sizes must be multiples of 32.")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = load_config()
    cfg["detector"].update(weights=args.weights, device="cpu")
    target_fps = cfg["decision"]["sample_fps"]
    frames, source_fps = sample_video(args.clip, target_fps)
    height, width = frames[0].shape[:2]
    with args.clip.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "clip": args.clip.name,
        "clip_sha256": source_hash,
        "source_size": [width, height],
        "source_fps": source_fps,
        "target_sample_fps": target_fps,
        "sampled_frames": len(frames),
        "system": platform.platform(),
        "inference_threads": args.threads,
        "versions": {"torch": torch.__version__, "opencv": cv2.__version__,
                     "ultralytics": ultralytics.__version__},
        "detector_calls": [profile_detector(cfg, size, frames, args.repeats) for size in args.sizes],
        "offline_pipeline_image_size": cfg["detector"]["image_size"],
        "offline_pipeline_seconds": [],
    }
    with TemporaryDirectory() as folder:
        cfg["logging"]["event_log"] = str(Path(folder) / "activity.csv")
        for _ in range(args.repeats):
            start = perf_counter()
            result = process_video(args.clip, cfg=cfg, out_dir=folder)
            if result["frames_processed"] != len(frames):
                raise RuntimeError("Offline replay produced an unexpected number of samples.")
            report["offline_pipeline_seconds"].append(round(perf_counter() - start, 3))

    content = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
