"""Compare the offline full-frame and tiled detectors on the same labeled video frames."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark_labels import check_targets  # noqa: E402
from src.config import load_config  # noqa: E402
from src.detector import build_detector  # noqa: E402
from src.pipeline import OfflineDetector  # noqa: E402
from src.zone import WatchZone  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", default=640, type=int, help="Full-frame model input size.")
    parser.add_argument("--detail-area", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()
    cfg = load_config()
    cfg["detector"].update(weights=str(args.weights.resolve()), device="cpu", threads=2)
    if args.detail_area:
        WatchZone(*args.detail_area)
        cfg["offline"]["detail_zone"] = dict(zip(("left", "top", "right", "bottom"), args.detail_area))
    cv2.setNumThreads(1)
    detector = build_detector(cfg, image_size=args.size)
    zone = WatchZone(**cfg["watch_zone"])
    scanners = {label: OfflineDetector(detector, zone, cfg, detail, args.size)
                for label, detail in (("standard", False), ("detail", True))}
    references = json.loads(args.references.read_text(encoding="utf-8"))["review"]
    capture = cv2.VideoCapture(str(args.video))
    results = []
    try:
        for reference in references:
            capture.set(cv2.CAP_PROP_POS_MSEC, reference["time_s"] * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode the labeled sample at {reference['time_s']} s.")
            for label, scanner in scanners.items():
                began = perf_counter()
                detections = scanner.detect(frame)
                elapsed = perf_counter() - began
                scored = check_targets(detections, reference, frame.shape, cfg["decision"]["accept_confidence"])
                results.append({"time_s": reference["time_s"], "variant": label, "passes": len(scanner.analysis["passes"]),
                                "matches": sum(item["correct_label_at_confirmation_threshold"] for item in scored),
                                "references": len(scored), "inference_ms": round(elapsed * 1000, 1), "targets": scored})
    finally:
        capture.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"full_frame_size": args.size, "samples": results}, indent=2) + "\n",
                           encoding="utf-8")
    for row in results:
        print(f"{row['time_s']:g}s {row['variant']}: {row['matches']}/{row['references']} given {row['passes']} passes")


if __name__ == "__main__":
    main()
