"""Run a CPU camera session independently of the dashboard."""

from __future__ import annotations

import csv
from collections import deque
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

from .alert_hook import AlertHook
from .annotate import draw
from .boundary import Boundary
from .classes import WILD
from .config import resolve
from .confirm import TemporalConfirmer
from .decision import CLEAR
from .detector import build_detector
from .explain import write_json
from .live_capture import LatestFrameCapture, open_capture
from .live_analysis import analyze_live
from .live_detector import ZoneDetector
from .live_settings import (
    ALERT_FIELDS, ALERT_TYPES, DEGRADED, EXIT, EXTERNAL_ALERT_TYPES, FENCE_ALERTS, OFFLINE,
    PERSON_EXIT, PERSON_IN_FENCE, validate_alert_rules, validate_live_settings,
)
from .live_timing import LiveTiming
from .live_storage import DecisionTraceWriter
from .specialist import SpecialistSupplement
from .zone import WatchZone

class LiveSession:
    def __init__(self, source, cfg, *, opener=open_capture, detector_factory=build_detector, cleanup=None,
                 sample_observer=None, render_preview=True):
        self.source = source
        self.cfg = deepcopy(cfg)
        self.cfg["detector"]["device"] = "cpu"
        self.settings = self.cfg["live"]
        self.zone = WatchZone(**self.cfg.get("watch_zone", {}))
        self.boundary = Boundary.from_settings(self.settings, self.zone)
        if self.settings.get("specialist_policy") == "fence" and (
                self.boundary is None or WILD not in self.settings.get("boundary_groups", ())):
            self.settings.pop("specialist_weights", None)
        detail = self.settings.get("detail_zone")
        self.detail_zone = WatchZone(**detail) if detail else None
        validate_live_settings(self.cfg, self.settings)
        self.timing = LiveTiming(self.settings["sample_fps"])
        hook = self.cfg.get("alert_hook", {})
        self.alert_hook = AlertHook(hook, EXTERNAL_ALERT_TYPES) if hook.get("enabled", False) else None
        self.detector_factory = detector_factory
        self.cleanup = cleanup
        self.sample_observer = sample_observer
        self.render_preview = render_preview
        reuse_replay_buffers = not render_preview and opener is open_capture
        if opener is open_capture:
            decoder_threads = self.settings.get("decoder_threads")
            if source.kind in {"replay", "playlist"}:
                decoder_threads = self.settings.get("replay_decoder_threads", decoder_threads)
            opener = partial(open_capture, decoder_threads=decoder_threads)
        self.reader = LatestFrameCapture(
            source, timeout_ms=self.settings["timeout_ms"],
            reconnect_seconds=self.settings["reconnect_seconds"], opener=opener,
            reuse_replay_buffers=reuse_replay_buffers,
        )
        self.output = resolve(cfg, cfg["logging"]["out_dir"]) / "live" / uuid4().hex[:12]
        self.trace_writer = DecisionTraceWriter(self.output / "decisions.jsonl",
                                                limit_bytes=cfg["logging"].get("live_trace_limit_bytes"))
        self.stop_flag = Event()
        self.lock = Lock()
        self.recent_alerts = deque(maxlen=30)
        self.track_entry_evidence = {}
        self.recent_decisions = deque(maxlen=120)
        self.recent_results = deque(maxlen=30)
        self.last_alert_at = {}
        self.alert_count = 0
        self.frame_count = 0
        self.skipped = 0
        self.discarded_after_selection = 0
        self.last_result = {}
        self.startup_preview = None
        self.error = ""
        self.last_review = None
        self.boundary_guide = None
        self.resource_use = {}
        self.process = psutil.Process()
        self.state = "STARTING"
        self.thread = Thread(target=self._run, name="watch-zone-analysis", daemon=True)

    def start(self):
        if self.alert_hook is not None:
            self.alert_hook.start()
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
                "discarded_after_selection": self.discarded_after_selection,
                "timing": self.timing.snapshot(),
                "trace_storage": self.trace_writer.snapshot(),
                "read_interruptions": failures, "recent_analyzed_fps": rate,
                "capture_age_ms": round((monotonic() - last_frame.received) * 1000)
                if last_frame is not None and live else None,
                "alert_count": self.alert_count, "alerts": list(self.recent_alerts),
                "decisions": list(self.recent_decisions),
                "last_result": dict(self.last_result),
                "resource_use": dict(self.resource_use), "last_review": self.last_review,
                "error": self.error, "boundary_guide": self.boundary_guide,
                "startup_preview": self.startup_preview,
                "external_alerts": self.alert_hook.counters() if self.alert_hook is not None else {},
            }

    def _alert(self, status, reason, frame=None, jpeg=None, *, track_id=None, explanation=None,
               entry_evidence=None):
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
            source=(frame.clip_label if frame and frame.clip_label else self.source.label),
            source_seconds=round(frame.source_seconds, 3) if frame and frame.source_seconds is not None else "",
            status=status, reason=reason, watch_zone=self.zone.as_row(),
            model=Path(self.cfg["detector"]["weights"]).name,
            frame_to_alert_ms=round((monotonic() - frame.received) * 1000, 1) if frame else "",
            evidence=evidence,
            entry_evidence=str(self.output / entry_evidence["image"])
            if entry_evidence and entry_evidence.get("image") else "",
            exit_evidence=evidence if status in {EXIT, PERSON_EXIT} else "",
            track_id=track_id if track_id is not None else "",
            exit_boundary=self.boundary.as_row() if track_id is not None else "",
            clip_index=frame.clip_index if frame and frame.clip_index is not None else "",
        )
        trace = {
            "schema_version": 1, "alert": status, "reason": reason, "event_id": event_id,
            "track_id": track_id, "source_seconds": row["source_seconds"], "timestamp_utc": row["timestamp_utc"],
            **(explanation or {}),
        }
        if entry_evidence:
            trace["entry_evidence"] = entry_evidence
        if status in {EXIT, PERSON_EXIT}:
            trace["exit_evidence"] = {
                "image": f"{event_id}.jpg" if evidence else None,
                "timestamp_utc": row["frame_received_utc"] or row["timestamp_utc"],
                "source_seconds": row["source_seconds"],
                "track_id": track_id,
            }
        write_json(self.output / f"{event_id}.json", trace)
        with (self.output / "alerts.csv").open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=ALERT_FIELDS)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if track_id is None:
            self.last_alert_at[status] = now
        with self.lock:
            self.alert_count += 1
            self.recent_alerts.appendleft({**row, "explanation": trace})
        if self.alert_hook is not None:
            self.alert_hook.submit(row)

    def _save_entry_evidence(self, frame, detections, status, item):
        """Save the first confirmed inside frame for a track as crossing proof."""
        track_id = item.get("track_id")
        if track_id is None:
            return None
        image = self._jpeg(frame.image, detections, status, evidence=True)
        if not image:
            return None
        self.output.mkdir(parents=True, exist_ok=True)
        filename = f"track-{track_id:05d}-entry.jpg"
        (self.output / filename).write_bytes(image)
        return {
            "image": filename,
            "track_id": track_id,
            "timestamp_utc": datetime.fromtimestamp(frame.received_wall, timezone.utc)
            .isoformat(timespec="milliseconds"),
            "source_seconds": round(frame.source_seconds, 3) if frame.source_seconds is not None else None,
            "sequence": frame.sequence,
            "score": round(float(item.get("confidence", 0)), 4),
            "position": item.get("boundary_position"),
        }

    def _record_decision(self, trace):
        """Keep a bounded live timeline and append every analyzed sample to disk."""
        self.trace_writer.append(trace)
        summary = {
            "sequence": trace["sequence"], "timestamp_utc": trace["frame_received_utc"],
            "source_seconds": trace.get("source_seconds"), "status": trace["status"],
            "reason": trace["reason"], "detections": trace["detections"],
            "groups": trace["groups"], "fence_events": trace.get("fence_events", []),
            "quality": trace.get("quality"),
            "image_size_px": trace["image_size_px"], "watch_zone": trace["watch_zone"],
            "fence_outline": trace.get("fence_outline"), "score_threshold": trace["score_threshold"],
        }
        if "possible_fence_events" in trace:
            summary["possible_fence_events"] = trace["possible_fence_events"]
        with self.lock:
            self.recent_decisions.append(summary)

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

    def _run(self):
        final_state = "ERROR"
        webcam = self.source.kind == "webcam"
        error_stage = "camera" if webcam else "detector"
        try:
            if webcam:
                self._set_state("CONNECTING")
                self.reader.start()
                wait_seconds = self.settings["timeout_ms"] / 1000 + self.settings["reconnect_seconds"]
                _, first, _, _ = self.reader.wait_after(0, wait_seconds)
                if self.stop_flag.is_set():
                    final_state = "STOPPED"
                    return
                if first is None:
                    with self.lock:
                        self.error = self.reader.startup_error or "webcam_timeout"
                    return
                preview = self._jpeg(first.image, [], CLEAR) if self.render_preview else None
                with self.lock:
                    self.startup_preview = preview
                    self.state = "STARTING"
                error_stage = "detector"
            if weights := self.settings.get("specialist_weights"):
                base = SpecialistSupplement(self.cfg, image_size=self.settings["image_size"],
                                            specialist_path=resolve(self.cfg, weights),
                                            specialist_size=self.settings.get("specialist_size", 832),
                                            policy=self.settings.get("specialist_policy", "adaptive"))
            else:
                base = self.detector_factory(self.cfg, image_size=self.settings["image_size"])
            warmup_detector = base.primary if isinstance(base, SpecialistSupplement) and base.policy == "fence" else base
            warmup_detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
            decision = self.cfg["decision"]
            confirmer = TemporalConfirmer(decision["confirm_frames"], decision["buffer_frames"],
                                          decision["accept_confidence"],
                                          specialist_confidence_by_label=(
                                              self.settings.get("specialist_min_confidence_by_label", {})
                                              if self.settings.get("specialist_weights") else None
                                          ),
                                          specialist_confirm_frames_by_label=(
                                              self.settings.get("specialist_confirm_frames_by_label", {})
                                              if self.settings.get("specialist_weights") else None
                                          ))
            review_detector = None
            weights = self.settings.get("night_review_weights")
            if weights and self.settings.get("night_review_mode", "auto") != "off":
                self.settings["review_confidence"] = decision["accept_confidence"]
                review_config = deepcopy(self.cfg)
                path = resolve(self.cfg, weights)
                review_config["detector"].update(weights=str(path), confidence=0.30)
                review_detector = build_detector(review_config, image_size=640)
                review_detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
            crop_detector = base.primary if isinstance(base, SpecialistSupplement) and base.policy == "fence" else base
            detector = ZoneDetector(base, self.zone, self.settings, self.settings["sample_fps"],
                                    detail_zone=self.detail_zone, review_detector=review_detector,
                                    crop_detector=crop_detector)
            if self.stop_flag.is_set():
                final_state = "STOPPED"
            else:
                if not webcam:
                    self.reader.start()
                error_stage = "processing"
                final_state = analyze_live(self, detector, confirmer)
        except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
            # Do not put capture URLs or library errors containing credentials in the dashboard.
            with self.lock:
                self.error = f"{error_stage}:{type(exc).__name__}"
            final_state = "STOPPED" if self.stop_flag.is_set() else "ERROR"
        finally:
            self.reader.stop()
            if self.reader.thread.ident is not None:
                self.reader.thread.join()
            self.reader.release_frame()
            if self.alert_hook is not None:
                self.alert_hook.close()
            if self.cleanup is not None:
                self.cleanup()
            self._set_state(final_state)
