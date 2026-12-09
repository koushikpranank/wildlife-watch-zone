"""Read one camera or a paced recording into a newest-frame buffer."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import cv2


@dataclass(frozen=True)
class VideoSource:
    kind: str
    target: str | int = field(repr=False)
    label: str

    @classmethod
    def webcam(cls, index):
        if index < 0:
            raise ValueError("Choose a nonnegative webcam index.")
        return cls("webcam", index, f"Webcam {index}")

    @classmethod
    def rtsp(cls, url):
        url = url.strip()
        parsed = urlsplit(url)
        if parsed.scheme not in {"rtsp", "rtsps"} or not parsed.hostname:
            raise ValueError("Enter an RTSP or RTSPS address for an authorized camera or recorder.")
        return cls("rtsp", url, f"CCTV {parsed.hostname}")

    @classmethod
    def replay(cls, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError("Choose a video file to replay.")
        return cls("replay", str(path), path.name)


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    generation: int
    received: float
    received_wall: float
    source_seconds: float | None
    image: object = field(repr=False)


def open_capture(source, timeout_ms, *, decoder_threads=None):
    if source.kind == "webcam":
        return cv2.VideoCapture(source.target)
    params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]
    if source.kind == "rtsp":
        params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                       cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])
    thread_property = getattr(cv2, "CAP_PROP_N_THREADS", None)
    if decoder_threads and thread_property is not None:
        capture = cv2.VideoCapture(source.target, cv2.CAP_FFMPEG, [*params, thread_property, decoder_threads])
        if capture.isOpened():
            return capture
        capture.release()
    capture = cv2.VideoCapture(source.target, cv2.CAP_FFMPEG, params)
    if source.kind == "replay" and not capture.isOpened():
        capture.release()
        return cv2.VideoCapture(source.target)
    return capture


class LatestFrameCapture:
    def __init__(self, source, *, timeout_ms, reconnect_seconds, opener=open_capture):
        self.source = source
        self.timeout_ms = timeout_ms
        self.reconnect_seconds = reconnect_seconds
        self.opener = opener
        self.stop_flag = Event()
        self.condition = Condition()
        self.thread = Thread(target=self._run, name="watch-zone-capture", daemon=True)
        self.state = "CONNECTING"
        self.frame = None
        self.sequence = 0
        self.generation = 0
        self.failures = 0

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        with self.condition:
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return self.state, self.frame, self.sequence, self.failures

    def release_frame(self):
        with self.condition:
            self.frame = None

    def _set_state(self, state, *, clear=False, failed=False):
        with self.condition:
            self.state = state
            if clear:
                self.frame = None
            if failed:
                self.failures += 1
            self.condition.notify_all()

    def wait_after(self, sequence, timeout):
        with self.condition:
            self.condition.wait_for(
                lambda: self.stop_flag.is_set() or self.state in {"ENDED", "ERROR"}
                or (self.frame is not None and self.frame.sequence > sequence),
                timeout,
            )
            return self.state, self.frame, self.sequence, self.failures

    def _read(self, capture):
        replay = self.source.kind == "replay"
        fps = capture.get(cv2.CAP_PROP_FPS) if replay else 0
        if not isfinite(fps) or fps <= 0:
            fps = 25.0
        start = monotonic()
        index = 0
        self.generation += 1
        while not self.stop_flag.is_set():
            ok, image = capture.read()
            if not ok or image is None or image.size == 0:
                return
            source_seconds = index / fps if replay else None
            if replay and self.stop_flag.wait(max(0.0, start + source_seconds - monotonic())):
                return
            with self.condition:
                self.sequence += 1
                self.frame = CapturedFrame(self.sequence, self.generation, monotonic(), time(),
                                           source_seconds, image)
                self.state = "REPLAYING" if replay else "LIVE"
                self.condition.notify_all()
            index += 1

    def _run(self):
        while not self.stop_flag.is_set():
            capture = None
            opened = False
            before = self.sequence
            try:
                capture = self.opener(self.source, self.timeout_ms)
                opened = capture.isOpened()
                if opened:
                    self._read(capture)
            except (cv2.error, OSError):
                pass
            finally:
                if capture is not None:
                    capture.release()
            if self.stop_flag.is_set():
                break
            if self.source.kind == "replay":
                self._set_state("ENDED" if opened and self.sequence > before else "ERROR")
                return
            self._set_state("RECONNECTING", clear=True, failed=True)
            self.stop_flag.wait(self.reconnect_seconds)
        self._set_state("STOPPED", clear=True)
