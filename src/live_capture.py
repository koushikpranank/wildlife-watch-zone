"""Read one camera or a paced recording into a newest-frame buffer."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from itertools import cycle
from math import isfinite
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import cv2


@dataclass(frozen=True)
class VideoSource:
    kind: str
    target: str | int | tuple[str, ...] = field(repr=False)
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

    @classmethod
    def playlist(cls, paths):
        entries = tuple(cls.replay(path).target for path in paths)
        if not entries:
            raise ValueError("A replay playlist needs at least one recording.")
        return cls("playlist", entries, "Looping replay")


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    generation: int
    received: float
    received_wall: float
    source_seconds: float | None
    image: object = field(repr=False)
    clip_index: int | None = None
    clip_label: str | None = None


def open_capture(source, timeout_ms, *, decoder_threads=None):
    if source.kind == "webcam":
        if sys.platform == "darwin":
            capture = cv2.VideoCapture(source.target, cv2.CAP_AVFOUNDATION)
            if capture.isOpened():
                return capture
            capture.release()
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
    def __init__(self, source, *, timeout_ms, reconnect_seconds, opener=open_capture, reuse_replay_buffers=False):
        self.source = source
        self.timeout_ms = timeout_ms
        self.reconnect_seconds = reconnect_seconds
        self.opener = opener
        self.reuse_replay_buffers = reuse_replay_buffers
        self.replay_image = None
        self.stop_flag = Event()
        self.condition = Condition()
        self.thread = Thread(target=self._run, name="watch-zone-capture", daemon=True)
        self.state = "CONNECTING"
        self.frame = None
        self.sequence = 0
        self.generation = 0
        self.failures = 0
        self.exposure = {}
        self.startup_error = None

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
            self.replay_image = None

    def playlist_exposure(self):
        with self.condition:
            return dict(self.exposure)

    def _set_state(self, state, *, clear=False, failed=False, startup_error=None):
        with self.condition:
            self.state = state
            self.startup_error = startup_error
            if clear:
                self.frame = None
                self.replay_image = None
            if failed:
                self.failures += 1
            self.condition.notify_all()

    def wait_after(self, sequence, timeout, *, sample_after=0):
        with self.condition:
            self.condition.wait_for(
                lambda: self.stop_flag.is_set() or self.state in {"ENDED", "ERROR"}
                or (self.frame is not None and self.frame.sequence > sequence),
                timeout,
            )
            frame = self.frame
            if (frame is not None and frame.sequence > sequence and self.replay_image is not None
                    and monotonic() >= sample_after):
                frame = replace(frame, image=self.replay_image.copy())
            return self.state, frame, self.sequence, self.failures

    def _read(self, capture, source, clip_index):
        replay = source.kind == "replay"
        reuse = replay and self.reuse_replay_buffers
        staging = None
        fps = capture.get(cv2.CAP_PROP_FPS) if replay else 0
        if not isfinite(fps) or fps <= 0:
            fps = 25.0
        start = monotonic()
        last_frame = start
        retry_window = min(self.timeout_ms / 1000, 2)
        index = 0
        self.generation += 1
        while not self.stop_flag.is_set():
            ok, image = capture.read(staging) if reuse else capture.read()
            if not ok or image is None or image.size == 0:
                if (source.kind == "webcam" and monotonic() - last_frame < retry_window
                        and not self.stop_flag.wait(0.04)):
                    continue
                return
            last_frame = monotonic()
            source_seconds = index / fps if replay else None
            if replay and self.stop_flag.wait(max(0.0, start + source_seconds - monotonic())):
                return
            with self.condition:
                if reuse:
                    # Alternate the decode destination and the latest image. A selected
                    # sample gets its own copy before the producer can reuse either buffer.
                    staging, self.replay_image = self.replay_image, image
                self.sequence += 1
                self.frame = CapturedFrame(self.sequence, self.generation, monotonic(), time(),
                                           source_seconds, None if reuse else image, clip_index,
                                           source.label if clip_index is not None else None)
                if clip_index is not None:
                    self.exposure[clip_index] = self.exposure.get(clip_index, 0.0) + 1 / fps
                self.state = "REPLAYING" if replay else "LIVE"
                self.condition.notify_all()
            index += 1

    def _run(self):
        playlist = (cycle(enumerate(VideoSource("replay", path, Path(path).name) for path in self.source.target))
                    if self.source.kind == "playlist" else None)
        startup_deadline = monotonic() + self.timeout_ms / 1000
        while not self.stop_flag.is_set():
            clip_index, source = next(playlist) if playlist is not None else (None, self.source)
            capture = None
            opened = False
            before = self.sequence
            try:
                capture = self.opener(source, self.timeout_ms)
                opened = capture.isOpened()
                if opened:
                    self._read(capture, source, clip_index)
            except (cv2.error, OSError):
                pass
            finally:
                if capture is not None:
                    capture.release()
            if self.stop_flag.is_set():
                break
            if playlist is not None:
                if opened and self.sequence > before:
                    continue
                self._set_state("ERROR", clear=True, failed=True)
                return
            if self.source.kind == "replay":
                self._set_state("ENDED" if opened and self.sequence > before else "ERROR")
                return
            if self.source.kind == "webcam" and self.sequence == 0 and monotonic() >= startup_deadline:
                self._set_state("ERROR", clear=True, failed=True,
                                startup_error="webcam_no_frame" if opened else "webcam_open_failed")
                return
            self._set_state("RECONNECTING", clear=True, failed=True)
            self.stop_flag.wait(self.reconnect_seconds)
        self._set_state("STOPPED", clear=True)
