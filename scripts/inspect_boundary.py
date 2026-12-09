"""Save an edge guide and a detection map for a marked image or video frame."""

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.animal_tracks import AnimalTracker  # noqa: E402
from src.annotate import draw  # noqa: E402
from src.boundary import Boundary, edge_guide  # noqa: E402
from src.classes import LIVESTOCK, WILD  # noqa: E402
from src.config import load_config  # noqa: E402
from src.decision import CLEAR  # noqa: E402
from src.detector import build_detector  # noqa: E402
from src.zone import WatchZone  # noqa: E402


def get_frame(path, seconds):
    if seconds is None:
        frame = cv2.imread(str(path))
    else:
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            _, frame = capture.read()
        finally:
            capture.release()
    if frame is None:
        raise ValueError("Unable to read the reference image or video timestamp.")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("--seconds", type=float, help="Select a frame from a video instead of opening an image")
    parser.add_argument("--weights")
    parser.add_argument("--vertex", action="append", nargs=2, type=float, metavar=("X_PERCENT", "Y_PERCENT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config()
    if args.weights:
        cfg["detector"]["weights"] = args.weights
    cfg["detector"]["device"] = "cpu"
    cfg["detector"]["threads"] = 2
    zone = WatchZone(**cfg.get("watch_zone", {}))
    boundary = Boundary(tuple((x / 100, y / 100) for x, y in args.vertex)) if args.vertex else Boundary.from_zone(zone)
    frame = get_frame(args.media, args.seconds)
    cfg_score = cfg["decision"]["accept_confidence"]
    model = build_detector(cfg, image_size=cfg["detector"]["image_size"])
    detections = [item for item in model.detect(frame) if item["confidence"] >= cfg_score]
    tracker = AnimalTracker(boundary, groups=[LIVESTOCK, WILD], confidence=cfg_score)
    mapped, _ = tracker.update(detections, frame.shape, 0)
    args.output.mkdir(parents=True, exist_ok=True)
    items = {"edge-guide.jpg": edge_guide(frame, boundary),
             "animal-map.jpg": draw(frame, mapped, zone, CLEAR, boundary=boundary, overlay="markers")}
    for name, picture in items.items():
        if not cv2.imwrite(str(args.output / name), picture):
            raise OSError(f"Unable to save {name}.")


if __name__ == "__main__":
    main()
