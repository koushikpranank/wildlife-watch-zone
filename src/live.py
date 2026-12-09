"""Run a CPU camera session independently of the dashboard."""

from __future__ import annotations

import csv
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from .annotate import draw
from .config import resolve
from .confirm import TemporalConfirmer
from .detector import Detector
from .live_capture import LatestFrameCapture, open_capture
from .live_detector import ZoneDetector
from .pipeline import inspect_frame
from .zone import WatchZone

OFFLINE = "CAMERA OFFLINE"
DEGRADED = "DEGRADED VIEW"
ALERT_TYPES = ("WILDLIFE", "WILDLIFE + PERSON", "PERSON", "LIVESTOCK", OFFLINE, DEGRADED)
ALERT_FIELDS = (
    "event_id", "timestamp_utc", "frame_received_utc", "source", "source_seconds",
    "status", "reason", "watch_zone", "model", "frame_to_alert_ms", "evidence",
)


class LiveSession:
    def __init__(self, source, cfg, *, opener=open_capture, detector_factory=Detector, cleanup=None):
        self.source = source
        self.cfg = deepcopy(cfg)
        self.cfg["detector"]["device"] = "cpu"
        self.settings = self.cfg["live"]
        self.zone = WatchZone(**self.cfg.get("watch_zone", {}))
        self._validate_settings()
        self.detector_factory = detector_factory
        self.cleanup = cleanup
        self.reader = LatestFrameCapture(
            source, timeout_ms=self.settings["timeout_ms"],
            reconnect_seconds=self.settings["reconnect_seconds"], opener=opener,
        )
        self.output = resolve(cfg, cfg["logging"]["out_dir"]) / "live" / uuid4().hex[:12]
        self.stop_flag = Event()
        self.lock = Lock()
        self.recent_alerts = deque(maxlen=30)
        self.recent_results = deque(maxlen=30)
        self.last_alert_at = {}
        self.alert_count = 0
        self.frame_count = 0
        self.skipped = 0
        self.last_result = {}
        self.state = "STARTING"
        self.thread = Thread(target=self._run, name="watch-zone-analysis", daemon=True)

    def _validate_settings(self):
        settings = self.settings
        if not all(settings[key] > 0 for key in (
            "sample_fps", "max_crop_fps", "probe_seconds", "stale_seconds", "timeout_ms", "reconnect_seconds",
        )):
            raise ValueError("Live rates, buffer age, and reconnect settings must be positive.")
        if settings["crop_mode"] not in {"off", "fixed", "adaptive"}:
            raise ValueError("Choose off, fixed, or adaptive crop processing.")
        for key in ("image_size", "crop_size"):
            if settings[key] < 32 or settings[key] % 32:
                raise ValueError("Live image sizes must be positive multiples of 32.")
        if settings["cooldown_seconds"] < 0 or set(settings["alert_statuses"]) - set(ALERT_TYPES):
            raise ValueError("Invalid live alert rules.")

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.reader.stop()

    def running(self):
        return self.thread.is_alive() or self.reader.thread.is_alive()

    def _set_state(self, state):
        with self.lock:
            self.state = state

    def snapshot(self):
        _, last_frame, captured, failures = self.reader.snapshot()
        live = self.running()
        with self.lock:
            rate = None
            if len(self.recent_results) > 1:
                rate = round((len(self.recent_results) - 1) /
                             (self.recent_results[-1] - self.recent_results[0]), 1)
            return {
                "state": self.state, "running": live, "source": self.source.label,
                "captured": captured, "analyzed": self.frame_count, "skipped": self.skipped,
                "read_interruptions": failures, "recent_analyzed_fps": rate,
                "capture_age_ms": round((monotonic() - last_frame.received) * 1000)
                if last_frame is not None and live else None,
                "alert_count": self.alert_count, "alerts": list(self.recent_alerts),
                "last_result": dict(self.last_result),
            }

    def _alert(self, status, reason, frame=None, jpeg=None):
        if status not in self.settings["alert_statuses"]:
            return
        now = monotonic()
        if now - self.last_alert_at.get(status, float("-inf")) < self.settings["cooldown_seconds"]:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        event_id = f"{self.output.name}-{self.alert_count + 1:04d}"
        evidence = ""
        if jpeg:
            evidence_file = self.output / f"{event_id}.jpg"
            evidence_file.write_bytes(jpeg)
            evidence = str(evidence_file)
        row = dict(
            event_id=event_id, timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            frame_received_utc=datetime.fromtimestamp(frame.received_wall, timezone.utc)
            .isoformat(timespec="milliseconds") if frame else "",
            source=self.source.label,
            source_seconds=round(frame.source_seconds, 3) if frame and frame.source_seconds is not None else "",
            status=status, reason=reason, watch_zone=self.zone.as_row(),
            model=Path(self.cfg["detector"]["weights"]).name,
            frame_to_alert_ms=round((monotonic() - frame.received) * 1000, 1) if frame else "",
            evidence=evidence,
        )
        with (self.output / "alerts.csv").open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ALERT_FIELDS)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.last_alert_at[status] = now
        with self.lock:
            self.alert_count += 1
            self.recent_alerts.appendleft(row)

    def _jpeg(self, frame, detections, status):
        image = draw(frame, detections, self.zone, status)
        if image.shape[1] > 960:
            image = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
        return encoded.tobytes() if ok else None

    def _analyze(self, detector, confirmer):
        processed_sequence = 0
        generation = None
        previous_status = None
        offline = False
        bad_frames = 0
        next_time = 0.0
        while not self.stop_flag.is_set():
            state, frame, _, _ = self.reader.wait_after(processed_sequence, 0.15)
            now = monotonic()
            stale = state in {"LIVE", "REPLAYING"} and frame is not None and (
                now - frame.received > self.settings["stale_seconds"]
            )
            unavailable = state == "RECONNECTING" or stale
            if unavailable:
                self._set_state("STALE" if stale else state)
                if not offline:
                    confirmer.reset()
                    generation = None
                    previous_status = None
                    bad_frames = 0
                    self._alert(OFFLINE, "No fresh video frames")
                offline = True
                self.stop_flag.wait(0.15)
                continue
            offline = False

            if frame is None or frame.sequence <= processed_sequence:
                if state in {"ENDED", "ERROR"}:
                    return state
                self._set_state(state)
                continue
            if now < next_time:
                self.stop_flag.wait(min(0.15, next_time - now))
                continue
            if state != "ENDED":
                self._set_state(state)
            if generation != frame.generation:
                generation = frame.generation
                confirmer.reset()
                previous_status = None
                bad_frames = 0
            next_time = now + 1 / self.settings["sample_fps"]
            skipped = frame.sequence - processed_sequence - 1
            processed_sequence = frame.sequence
            detections, _, status, reason, _ = inspect_frame(frame.image, detector, self.zone, confirmer)
            recent_state, recent_frame, _, _ = self.reader.snapshot()
            if (self.stop_flag.is_set() or recent_state in {"RECONNECTING", "STOPPED"}
                    or recent_frame is None or recent_frame.generation != frame.generation
                    or monotonic() - frame.received > self.settings["stale_seconds"]):
                with self.lock:
                    self.skipped += skipped + 1
                continue
            previous_bad_frames = bad_frames
            bad_frames = bad_frames + 1 if detector.quality.degraded else 0
            jpeg = self._jpeg(frame.image, detections, status)
            if status != previous_status:
                self._alert(status, reason, frame, jpeg)
            if bad_frames >= 3 > previous_bad_frames:
                self._alert(DEGRADED, "Watch zone is very dark or has little visible contrast", frame, jpeg)
            previous_status = status
            with self.lock:
                self.state = state
                self.frame_count += 1
                self.recent_results.append(monotonic())
                self.skipped += skipped
                self.last_result = {
                    "jpeg": jpeg, "status": status, "reason": reason,
                    "degraded": bad_frames >= 3, "source_seconds": frame.source_seconds,
                    "frame_to_result_ms": round((monotonic() - frame.received) * 1000, 1),
                    "crop_passes": detector.crop_count,
                }
        return "STOPPED"

    def _run(self):
        final_state = "ERROR"
        try:
            base = self.detector_factory(self.cfg, image_size=self.settings["image_size"])
            base.detect(np.zeros((320, 320, 3), dtype=np.uint8))
            decision = self.cfg["decision"]
            confirmer = TemporalConfirmer(decision["confirm_frames"], decision["buffer_frames"],
                                          decision["accept_confidence"])
            detector = ZoneDetector(base, self.zone, self.settings, self.settings["sample_fps"])
            if self.stop_flag.is_set():
                final_state = "STOPPED"
            else:
                self.reader.start()
                final_state = self._analyze(detector, confirmer)
        except (OSError, RuntimeError, ValueError, ImportError, cv2.error):
            final_state = "STOPPED" if self.stop_flag.is_set() else "ERROR"
        finally:
            self.reader.stop()
            if self.reader.thread.ident is not None:
                self.reader.thread.join()
            if self.cleanup is not None:
                self.cleanup()
            self._set_state(final_state)
