"""Capture a still frame for marking the virtual fence."""

from time import monotonic, sleep

import cv2

from .live_capture import open_capture


def reference_image(source, timeout_ms):
    capture = open_capture(source, timeout_ms, decoder_threads=1)
    try:
        frame = None
        saw_frame = False
        usable_frames = 0
        if capture.isOpened():
            deadline = monotonic() + min(2, timeout_ms / 1000)
            for _ in range(24):
                ok, candidate = capture.read()
                if ok and candidate is not None and candidate.size:
                    saw_frame = True
                    if not _is_blank(candidate):
                        frame = candidate
                        usable_frames += 1
                        if usable_frames >= 2:
                            break
                    else:
                        usable_frames = 0
                else:
                    usable_frames = 0
                if monotonic() >= deadline:
                    break
                if usable_frames < 2:
                    sleep(0.04)
    finally:
        capture.release()
    if frame is None:
        if saw_frame:
            raise ValueError("The camera returned only blank frames. Check the lens, privacy shutter, camera index, and lighting, then try again.")
        raise ValueError("Could not read a reference frame. Check the source and camera permissions.")
    return encode_reference_frame(frame)


def encode_reference_frame(frame):
    if frame is None or not frame.size or _is_blank(frame):
        raise ValueError("The camera returned a blank frame. Check the lens, privacy shutter, camera index, and lighting, then try again.")
    height, width = frame.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not prepare a reference image.")
    return encoded.tobytes()


def _is_blank(frame):
    """Reject the all-black/flat frames some webcams emit while starting up."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    minimum, maximum, _, _ = cv2.minMaxLoc(gray)
    deviation = float(cv2.meanStdDev(gray)[1][0, 0])
    return maximum <= 5 or (minimum >= 250 and maximum - minimum <= 1 and deviation < 0.1)
