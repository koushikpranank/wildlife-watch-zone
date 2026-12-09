"""Audit selected detections and measure CPU use of the paced live worker."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from copy import deepcopy
from pathlib import Path
from time import monotonic, process_time, sleep

import cv2
import numpy as np
import torch
import ultralytics

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.live import LiveSession  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from benchmark_labels import check_targets  # noqa: E402


PROFILES = {
    "baseline": {},
    "rate-3": {"sample_fps": 3},
    "size-320": {"image_size": 320},
    "economy": {"sample_fps": 3, "image_size": 320},
    "detail-640": {"image_size": 640},
    "night-clahe": {},
    "camera-trap": {"image_size": 640},
}


class ContrastDetector(Detector):
    """Experimental preprocessing applied inside inference, without changing production settings."""

    def __init__(self, cfg, *, image_size=None):
        super().__init__(cfg, image_size=image_size)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def detect(self, frame, *, image_size=None):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        lab = cv2.merge((self.clahe.apply(lightness), a, b))
        return super().detect(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), image_size=image_size)


def model_for(profile):
    return ContrastDetector if profile == "night-clahe" else Detector


def config_for(base, profile, output):
    cfg = deepcopy(base)
    cfg["detector"]["device"] = "cpu"
    cfg["live"].update(PROFILES[profile])
    cfg["logging"]["out_dir"] = str(output)
    return cfg


def audit_clip(clip, path, cfg, profile):
    factory = model_for(profile)
    detector = factory(cfg, image_size=cfg["live"]["image_size"])
    confidence = cfg["decision"]["accept_confidence"]
    capture = cv2.VideoCapture(str(path))
    try:
        rows = []
        for sample in clip["review"]:
            capture.set(cv2.CAP_PROP_POS_MSEC, sample["time_s"] * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Missing reference frame {clip['id']} at {sample['time_s']}s")
            detections = detector.detect(frame)
            others = [f"{det['raw_label']}:{det['confidence']:.2f}" for det in detections]
            qualifying = [det for det in detections if det["confidence"] >= confidence]
            rows.append({
                "clip": clip["id"], "condition": clip["condition"], "profile": profile,
                "time_s": sample["time_s"], "expected": sample["expected"],
                "confirming_labels": [det["raw_label"] for det in qualifying],
                "mapped_confirming_labels": [det["raw_label"] for det in qualifying if det["cls"] == "wild_animal"],
                "raw_labels": others, "targets": check_targets(detections, sample, frame.shape, confidence),
            })
        return rows
    finally:
        capture.release()


def time_session(clip, path, cfg, profile):
    session = LiveSession(VideoSource.replay(path), cfg, detector_factory=model_for(profile))
    session.start()
    deadline = monotonic() + 90
    began = cpu_start = None
    latencies = []
    last_count = 0
    try:
        while session.running():
            now = monotonic()
            if now > deadline:
                raise TimeoutError(f"The replay of {clip['id']} did not finish.")
            snapshot = session.snapshot()
            if began is None and snapshot["captured"]:
                began, cpu_start = now, process_time()
            if snapshot["analyzed"] > last_count:
                latencies.append(snapshot["last_result"]["frame_to_result_ms"])
                last_count = snapshot["analyzed"]
            sleep(0.01)
        cpu_end, ended = process_time(), monotonic()
        snapshot = session.snapshot()
    finally:
        session.stop()
        session.thread.join(5)
    if snapshot["state"] != "ENDED" or began is None:
        raise RuntimeError(f"No usable replay for {clip['id']}: {snapshot['state']}")
    wall = ended - began
    return {
        "clip": clip["id"], "condition": clip["condition"], "profile": profile,
        "cpu_s": round(cpu_end - cpu_start, 4), "paced_wall_s": round(wall, 4),
        "process_cpu_pct": round(100 * (cpu_end - cpu_start) / wall, 2),
        "captured": snapshot["captured"], "analyzed": snapshot["analyzed"],
        "p95_frame_to_result_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "alerts": [{k: row[k] for k in ("source_seconds", "status", "frame_to_alert_ms")}
                   for row in reversed(snapshot["alerts"])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("clips", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--camera-trap-weights", help="Optional MegaDetector checkpoint for animal presence")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["baseline"])
    parser.add_argument("--only-clips", nargs="+")
    parser.add_argument("--mode", choices=("audit", "paced"), required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("Threads and repeats must be positive.")
    if "camera-trap" in args.profiles and not args.camera_trap_weights:
        parser.error("The camera-trap comparison requires a MegaDetector checkpoint.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    cfg = load_config()
    cfg["detector"]["weights"] = args.weights
    clips = json.loads(args.manifest.read_text())["clips"]
    if args.only_clips:
        requested = set(args.only_clips)
        clips = [clip for clip in clips if clip["id"] in requested]
        if {clip["id"] for clip in clips} != requested:
            parser.error("One or more requested clips are missing from the manifest.")
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    rows = []
    for clip in clips:
        path = args.clips / clip["file"]
        with path.open("rb") as media:
            hashes[clip["id"]] = hashlib.file_digest(media, "sha256").hexdigest()
        for repeat in range(args.repeats):
            profiles = args.profiles if repeat % 2 == 0 else list(reversed(args.profiles))
            for profile in profiles:
                options = config_for(cfg, profile, args.output)
                if profile == "camera-trap":
                    options["detector"].update(weights=args.camera_trap_weights, confidence=0.30)
                if args.mode == "audit":
                    rows.extend(audit_clip(clip, path, options, profile))
                else:
                    result = time_session(clip, path, options, profile)
                    rows.append({"repeat": repeat + 1, **result})
                    print(json.dumps(rows[-1]), flush=True)
    metadata = dict(system=platform.platform(), threads=args.threads, torch_threads=torch.get_num_threads(),
                    opencv_threads=cv2.getNumThreads(),
                    versions={"torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__},
                    profiles={name: PROFILES[name] for name in args.profiles}, clip_sha256=hashes)
    (args.output / f"{args.mode}.json").write_text(json.dumps({"run": metadata, "rows": rows}, indent=2) + "\n")
    if args.mode == "paced" and rows:
        with (args.output / "paced.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
