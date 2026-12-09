"""Run a CPU camera session independently of the dashboard."""

from __future__ import annotations

import csv
from collections import Counter, deque
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
import psutil

from .annotate import draw
from .animal_tracks import AnimalTracker
from .boundary import Boundary, edge_guide
from .classes import LIVESTOCK, WILD
from .config import resolve
from .confirm import TemporalConfirmer
from .detector import build_detector
from .live_capture import LatestFrameCapture, open_capture
from .live_detector import ZoneDetector
from .pipeline import inspect_frame
from .zone import WatchZone

OFFLINE = "CAMERA OFFLINE"
DEGRADED = "DEGRADED VIEW"
EXIT = "ANIMAL EXIT"
ALERT_TYPES = ("WILDLIFE", "WILDLIFE + PERSON", "PERSON", "LIVESTOCK", OFFLINE, DEGRADED, EXIT)
ALERT_FIELDS = (
    "event_id", "timestamp_utc", "frame_received_utc", "source", "source_seconds",
    "status", "reason", "watch_zone", "model", "frame_to_alert_ms", "evidence", "track_id", "exit_boundary",
)


class LiveSession:
    def __init__(self, source, cfg, *, opener=open_capture, detector_factory=build_detector, cleanup=None):
        self.source = source
        self.cfg = deepcopy(cfg)
        self.cfg["detector"]["device"] = "cpu"
        self.settings = self.cfg["live"]
        self.zone = WatchZone(**self.cfg.get("watch_zone", {}))
        mode = self.settings.get("boundary_mode", "off")
        if mode == "polygon":
            self.boundary = Boundary(self.settings.get("boundary_points", ()))
        elif mode == "watch_zone":
            self.boundary = Boundary.from_zone(self.zone)
        else:
            self.boundary = None
        detail = self.settings.get("detail_zone")
        self.detail_zone = WatchZone(**detail) if detail else None
        self._validate_settings()
        self.detector_factory = detector_factory
        self.cleanup = cleanup
        if opener is open_capture:
            opener = partial(open_capture, decoder_threads=self.settings.get("decoder_threads"))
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
        self.error = ""
        self.last_review = None
        self.boundary_guide = None
        self.resource_use = {}
        self.process = psutil.Process()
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
        if (settings.get("boundary_mode", "off") not in {"off", "watch_zone", "polygon"}
                or not set(settings.get("boundary_groups", [LIVESTOCK])) <= {LIVESTOCK, WILD}
                or not 0 <= settings.get("boundary_margin", 0.015) <= 0.10):
            raise ValueError("Invalid animal boundary settings.")
        if (not 320 <= settings.get("preview_width", 960) <= 1920
                or settings.get("preview_fps", settings["sample_fps"]) <= 0
                or settings.get("detail_tiles", 1) not in (1, 2)
                or settings.get("overlay", "boxes") not in {"boxes", "markers"}):
            raise ValueError("Invalid live preview or detail settings.")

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
                "resource_use": dict(self.resource_use), "last_review": self.last_review,
                "error": self.error, "boundary_guide": self.boundary_guide,
            }

    def _alert(self, status, reason, frame=None, jpeg=None, *, track_id=None):
        if status not in self.settings["alert_statuses"]:
            return
        now = monotonic()
        # Each tracked transition is confirmed independently by the tracker.
        if track_id is None and now - self.last_alert_at.get(status, float("-inf")) < self.settings["cooldown_seconds"]:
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
            evidence=evidence, track_id=track_id if track_id is not None else "",
            exit_boundary=self.boundary.as_row() if track_id is not None else "",
        )
        with (self.output / "alerts.csv").open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ALERT_FIELDS)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if track_id is None:
            self.last_alert_at[status] = now
        with self.lock:
            self.alert_count += 1
            self.recent_alerts.appendleft(row)

    def _jpeg(self, frame, detections, status, *, review=(), evidence=False, exit_tracks=()):
        overlay = "boxes" if evidence else self.settings.get("overlay", "boxes")
        if overlay == "markers":
            confidence = self.cfg["decision"]["accept_confidence"]
            detections = [item for item in detections if item["confidence"] >= confidence]
        height, width = frame.shape[:2]
        limit = self.settings.get("preview_width", 960)
        if max(height, width) > limit:
            scale = limit / max(height, width)
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
            detections, review = (
                [{**item, "box": tuple(round(value * scale) for value in item["box"])} for item in group]
                for group in (detections, review)
            )
        exit_label = "EXIT " + " ".join(f"#{key}" for key in exit_tracks) if exit_tracks else ""
        image = draw(frame, detections, self.zone, status, exit_label, detail_zone=self.detail_zone,
                     overlay=overlay, review=review, boundary=self.boundary)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.settings.get("jpeg_quality", 83)])
        return encoded.tobytes() if ok else None

    def _analyze(self, detector, confirmer):
        processed_sequence = 0
        generation = None
        previous_status = None
        offline = False
        bad_frames = 0
        next_time = 0.0
        next_preview = 0.0
        last_resource = 0.0
        preview = preview_time = preview_counts = None
        boundary_counts = None
        tracker = (AnimalTracker(self.boundary, groups=self.settings.get("boundary_groups", [LIVESTOCK]),
                                 confidence=confirmer.tc, margin=self.settings.get("boundary_margin", 0.015),
                                 timeout=max(1.25, 2.5 / self.settings["sample_fps"]))
                   if self.boundary else None)
        alert_statuses = set(self.settings["alert_statuses"])
        self.process.cpu_percent()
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
                    if tracker is not None:
                        tracker.reset()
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
                next_preview = 0.0
                with self.lock:
                    self.last_review = None
                    self.boundary_guide = None
                if tracker is not None:
                    tracker.reset()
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
            exits = []
            if tracker is not None:
                if detector.quality.degraded:
                    # Low visibility breaks a track rather than creating a crossing.
                    tracker.reset()
                else:
                    detections, exits = tracker.update(detections, frame.image.shape, frame.received)
                if self.settings.get("boundary_edge_guide") and self.boundary_guide is None:
                    ok, encoded = cv2.imencode(".jpg", edge_guide(frame.image, self.boundary,
                                                                  self.settings.get("preview_width", 960)))
                    if ok:
                        with self.lock:
                            self.boundary_guide = encoded.tobytes()
            if now >= next_preview or detector.review_candidates:
                preview = self._jpeg(frame.image, detections, status, review=detector.review_candidates)
                preview_time = frame.source_seconds
                preview_counts = dict(Counter(item["cls"] for item in detections
                                              if item["in_zone"] and item["confidence"] >= confirmer.tc))
                boundary_counts = dict(Counter(item["boundary_position"] for item in detections
                                               if "boundary_position" in item and item["confidence"] >= confirmer.tc))
                next_preview = now + 1 / self.settings.get("preview_fps", self.settings["sample_fps"])
            alerts = []
            if status != previous_status and status in alert_statuses:
                alerts.append((status, reason))
            if bad_frames >= 3 > previous_bad_frames and DEGRADED in alert_statuses:
                alerts.append((DEGRADED, "Watch zone is very dark or has little visible contrast"))
            exit_tracks = [animal["track_id"] for animal in exits] if EXIT in alert_statuses else []
            if alerts or exit_tracks:
                evidence = self._jpeg(frame.image, detections, status, evidence=True, exit_tracks=exit_tracks)
                for alert_status, message in alerts:
                    self._alert(alert_status, message, frame, evidence)
                for animal in exits:
                    self._alert(EXIT, f"{animal['raw_label'].capitalize()} #{animal['track_id']} crossed out",
                                frame, evidence, track_id=animal["track_id"])
            previous_status = status
            if now - last_resource >= 1:
                resource = {"process_cpu_pct": self.process.cpu_percent(),
                            "rss_mib": round(self.process.memory_info().rss / (1024 ** 2))}
                with self.lock:
                    self.resource_use = resource
                last_resource = now
            with self.lock:
                self.state = state
                self.frame_count += 1
                self.recent_results.append(monotonic())
                self.skipped += skipped
                if detector.review_candidates:
                    self.last_review = {"count": len(detector.review_candidates), "source_seconds": frame.source_seconds,
                                        "received": now}
                self.last_result = {
                    "jpeg": preview, "preview_source_seconds": preview_time, "preview_counts": preview_counts,
                    "boundary_counts": boundary_counts,
                    "status": status, "reason": reason,
                    "degraded": bad_frames >= 3, "source_seconds": frame.source_seconds,
                    "frame_to_result_ms": round((monotonic() - frame.received) * 1000, 1),
                    "crop_passes": detector.crop_count, "review_passes": detector.review_passes,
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
            review_detector = None
            if weights := self.settings.get("night_review_weights"):
                self.settings["review_confidence"] = decision["accept_confidence"]
                review_config = deepcopy(self.cfg)
                review_config["detector"].update(weights=weights, confidence=0.30)
                review_detector = build_detector(review_config, image_size=640)
                review_detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
            detector = ZoneDetector(base, self.zone, self.settings, self.settings["sample_fps"],
                                    detail_zone=self.detail_zone, review_detector=review_detector)
            if self.stop_flag.is_set():
                final_state = "STOPPED"
            else:
                self.reader.start()
                final_state = self._analyze(detector, confirmer)
        except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
            # Do not put capture URLs or library errors containing credentials in the dashboard.
            with self.lock:
                self.error = type(exc).__name__
            final_state = "STOPPED" if self.stop_flag.is_set() else "ERROR"
        finally:
            self.reader.stop()
            if self.reader.thread.ident is not None:
                self.reader.thread.join()
            self.reader.release_frame()
            if self.cleanup is not None:
                self.cleanup()
            self._set_state(final_state)
