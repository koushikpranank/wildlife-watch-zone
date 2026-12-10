"""Capture a still frame for marking the virtual fence."""

from time import monotonic, sleep

import cv2

from .live_capture import open_capture


def reference_image(source, timeout_ms):
    capture = open_capture(source, timeout_ms, decoder_threads=1)
    try:
        frame = None
        if capture.isOpened():
            deadline = monotonic() + (min(2, timeout_ms / 1000) if source.kind == "webcam" else 0)
            while True:
                ok, frame = capture.read()
                if ok and frame is not None and frame.size:
                    break
                frame = None
                if monotonic() >= deadline:
                    break
                sleep(0.04)
    finally:
        capture.release()
    if frame is None:
        raise ValueError("Could not read a reference frame. Check the source and camera permissions.")
    height, width = frame.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not prepare a reference image.")
    return encoded.tobytes()
