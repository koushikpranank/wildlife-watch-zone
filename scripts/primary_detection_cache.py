"""Stream deterministic replay samples and share detections across ablations."""

from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from src.live_detector import measure_quality
from src.zone import WatchZone


def digest_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_row(stream, data):
    stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def cached_rows(directory, kind, fingerprint, build):
    """Open or build a content-keyed cache. Publish only complete recordings."""
    encoded = json.dumps({"version": 1, **fingerprint}, sort_keys=True, allow_nan=False)
    signature = json.loads(encoded)
    digest = sha256(encoded.encode()).hexdigest()
    path = directory / f"{kind}-{digest}.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            if json.loads(stream.readline()).get("signature") != signature:
                raise ValueError(f"Cache metadata does not match the run: {path}")
        return path
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write_row(stream, {"signature": signature})
            summary = build(stream)
            write_row(stream, {"summary": summary})
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    return path


def read_rows(path, summary=None):
    """Stream samples and optionally return capture totals through a dict."""
    with path.open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            if "summary" in row:
                if summary is not None:
                    summary.update(row["summary"])
                return
            yield row
    raise ValueError(f"Cache is missing its completion record: {path}")


@contextmanager
def open_replay(media):
    capture = cv2.VideoCapture(str(media))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {media}.")
        yield capture
    finally:
        capture.release()


def primary_cache(directory, media, cfg, factory, expected_frames):
    live = cfg["live"]
    zone = WatchZone(**cfg["watch_zone"])
    signature = {
        "media_sha256": digest_file(media),
        "weights_sha256": digest_file(Path(cfg["detector"]["weights"])),
        "image_size": live["image_size"],
        "sample_fps": live["sample_fps"],
        "confidence": cfg["detector"]["confidence"],
        "iou": cfg["detector"]["iou"],
        "class_map": cfg["class_map"],
        "quality_zone": cfg["watch_zone"],
        "opencv_version": cv2.__version__,
        "expected_frames": expected_frames,
    }

    def build(stream):
        detector = factory()
        analyzed, captured, sample = 0, 0, 0
        with open_replay(media) as capture:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or fps <= 0:
                raise ValueError(f"Video {media} has no valid source frame rate.")
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                index, captured = captured, captured + 1
                seconds = index / fps
                if seconds < sample / live["sample_fps"]:
                    continue
                sample = max(sample + 1, int(seconds * live["sample_fps"]) + 1)
                height, width = frame.shape[:2]
                write_row(stream, {
                    "frame_index": index, "seconds": seconds, "frame_size": [width, height],
                    "degraded": measure_quality(frame, zone).degraded,
                    "detections": detector.detect(frame),
                })
                analyzed += 1
        if expected_frames is not None and captured != expected_frames:
            raise ValueError(f"Incomplete replay for {media}: {captured} of {expected_frames} frames.")
        if not analyzed:
            raise ValueError(f"No frames could be analyzed in {media}.")
        return {"captured": captured, "analyzed": analyzed}

    return cached_rows(directory, "primary", signature, build)
