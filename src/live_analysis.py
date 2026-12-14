"""Frame pacing, inference, and decisions for a single live session."""

from collections import Counter
from datetime import datetime, timezone
from time import monotonic

import cv2

from .animal_tracks import AnimalTracker
from .boundary import edge_guide
from .classes import HUMAN, LIVESTOCK, WILD
from .explain import tracker_events
from .live_settings import DEGRADED, EXIT, OFFLINE, PERSON_EXIT, PERSON_IN_FENCE
from .pipeline import explain_sample, inspect_frame
from .specialist import SpecialistSupplement


def analyze_live(self, detector, confirmer):
    processed_sequence = 0
    generation = None
    previous_status = None
    offline = False
    bad_frames = 0
    next_time = 0.0
    next_preview = 0.0
    last_resource = 0.0
    preview = preview_time = preview_counts = None
    preview_tracks = []
    preview_sequence = None
    boundary_counts = None
    tracker = (AnimalTracker.from_settings(self.boundary, self.settings, confirmer.tc, self.settings["sample_fps"])
               if self.boundary else None)
    alert_statuses = set(self.settings["alert_statuses"])
    self.process.cpu_percent()
    while not self.stop_flag.is_set():
        state, frame, _, _ = self.reader.wait_after(processed_sequence, 0.15, sample_after=next_time)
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
                self._alert(OFFLINE, "No fresh video frames", explanation={
                    "rule": "capture_unavailable", "state": "stale" if stale else "reconnecting",
                    "stale_after_s": self.settings["stale_seconds"],
                    "last_frame_age_s": now - frame.received if frame else None,
                })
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
        if frame.image is None:
            continue
        if state != "ENDED":
            self._set_state(state)
        if generation != frame.generation:
            generation = frame.generation
            confirmer.reset()
            detector.camera_quality.reset()
            detector.request_track_uncertainty(None)
            if isinstance(detector.detector, SpecialistSupplement):
                detector.detector.reset_motion()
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
        scan_started = monotonic()
        specialist = detector.detector if isinstance(detector.detector, SpecialistSupplement) else None
        prior_passes = detector.crop_count + detector.review_passes
        prior_specialist_scans = specialist.scans if specialist else 0
        detections, confirmed, status, reason, _ = inspect_frame(frame.image, detector, self.zone, confirmer)
        scan_seconds = monotonic() - scan_started
        optional_passes = detector.crop_count + detector.review_passes - prior_passes
        if specialist:
            scan_delta = specialist.scans - prior_specialist_scans
            optional_passes += scan_delta if scan_delta >= 0 else specialist.scans
        recent_state, recent_frame, _, _ = self.reader.snapshot()
        if (self.stop_flag.is_set() or recent_state in {"RECONNECTING", "STOPPED"}
                or recent_frame is None or recent_frame.generation != frame.generation
                or monotonic() - frame.received > self.settings["stale_seconds"]):
            with self.lock:
                self.skipped += skipped + 1
                self.discarded_after_selection += 1
                self.timing.discard(skipped=skipped)
            continue
        previous_bad_frames = bad_frames
        bad_frames = bad_frames + 1 if detector.quality.degraded else 0
        exits = []
        if tracker is not None:
            if detector.quality.degraded:
                # Low visibility breaks a track rather than creating a crossing.
                tracker.reset()
                detector.request_track_uncertainty(None)
            else:
                detections, exits = tracker.update(detections, frame.image.shape, frame.received)
                detector.request_track_uncertainty(
                    tracker.uncertain_wildlife_region(frame.image.shape),
                    tracker.uncertain_wildlife_region(frame.image.shape, groups=(LIVESTOCK, WILD))
                    if self.settings["crop_mode"] == "track" else None,
                )
            if self.render_preview and self.settings.get("boundary_edge_guide") and self.boundary_guide is None:
                ok, encoded = cv2.imencode(".jpg", edge_guide(frame.image, self.boundary,
                                                              self.settings.get("preview_width", 960)))
                if ok:
                    with self.lock:
                        self.boundary_guide = encoded.tobytes()
        if self.render_preview and (now >= next_preview or detector.review_candidates):
            preview = self._jpeg(frame.image, detections, status, review=detector.review_candidates)
            preview_sequence = frame.sequence
            preview_time = frame.source_seconds
            preview_counts = dict(Counter(item["cls"] for item in detections
                                          if item["in_zone"] and item["confidence"] >= confirmer.tc))
            preview_tracks = [{
                "group": item["cls"], "label": item["raw_label"], "track_id": item.get("track_id"),
                "score": item["confidence"], "fence_position": item.get("boundary_position"),
                "in_zone": item["in_zone"],
            } for item in detections if item["cls"] in {HUMAN, LIVESTOCK, WILD}]
            boundary_counts = dict(Counter(item["boundary_position"] for item in detections
                                           if "boundary_position" in item and item["confidence"] >= confirmer.tc))
            if tracker is not None and HUMAN in tracker.groups:
                boundary_counts["people_inside"] = sum(
                    item["cls"] == HUMAN and item.get("boundary_position") == "inside"
                    and item["confidence"] >= confirmer.tc for item in detections
                )
            next_preview = now + 1 / self.settings.get("preview_fps", self.settings["sample_fps"])
        alerts = []
        if status != previous_status and status in alert_statuses:
            alerts.append((status, reason))
        if bad_frames >= 3 > previous_bad_frames and DEGRADED in alert_statuses:
            alerts.append((DEGRADED, "Watch zone is very dark or has little visible contrast"))
        tracked_alerts = []
        for item in detections:
            if item.get("boundary_entered"):
                proof = self._save_entry_evidence(frame, detections, status, item)
                if proof:
                    self.track_entry_evidence[item["track_id"]] = proof
        if PERSON_IN_FENCE in alert_statuses:
            tracked_alerts.extend((PERSON_IN_FENCE, item, "confirmed inside the fence",
                                   self.track_entry_evidence.get(item.get("track_id"))) for item in detections
                                  if item["cls"] == HUMAN and item.get("boundary_entered"))
        exit_tracks = []
        for item in exits:
            exit_status = PERSON_EXIT if item["cls"] == HUMAN else EXIT
            if exit_status in alert_statuses:
                exit_tracks.append(item["track_id"])
                tracked_alerts.append((exit_status, item, "crossed out",
                                       self.track_entry_evidence.pop(item.get("track_id"), None)))
            else:
                self.track_entry_evidence.pop(item.get("track_id"), None)
        trace = explain_sample(frame.image, detections, confirmed, status, reason, self.zone, confirmer,
                               detector, self.cfg)
        trace.update(sequence=frame.sequence, source_seconds=frame.source_seconds,
                     frame_received_utc=datetime.fromtimestamp(frame.received_wall, timezone.utc)
                     .isoformat(timespec="milliseconds"),
                     fence_state=("off" if tracker is None else
                                  "reset_poor_visibility" if detector.quality.degraded else "tracking"),
                     fence_outline=list(self.boundary.points) if self.boundary else None,
                     fence_events=tracker_events(detections, exits),
                     consecutive_degraded_frames=bad_frames, degraded_alert_required_frames=3,
                     zone_alert={"enabled": status in alert_statuses, "status_changed": status != previous_status,
                                 "cooldown_s": self.settings["cooldown_seconds"],
                                 "cooldown_remaining_at_sample_s": max(0, self.settings["cooldown_seconds"]
                                                                       - (now - self.last_alert_at.get(
                                                                           status, float("-inf"))))})
        if tracker is not None and tracker.possible_exits:
            trace["possible_fence_events"] = tracker.possible_exits
        self._record_decision(trace)
        if alerts or tracked_alerts:
            evidence = self._jpeg(frame.image, detections, status, evidence=True, exit_tracks=exit_tracks)
            for alert_status, message in alerts:
                self._alert(alert_status, message, frame, evidence, explanation={
                    "rule": "visibility" if alert_status == DEGRADED else "zone_transition", "sample": trace,
                })
            for alert_status, item, event, entry_evidence in tracked_alerts:
                track_id = item["track_id"]
                self._alert(alert_status, f"{item['raw_label'].capitalize()} #{track_id} {event}",
                            frame, evidence, track_id=track_id, explanation={
                                "rule": item["fence_trace"]["rule"], "fence": item["fence_trace"], "sample": trace,
                            }, entry_evidence=entry_evidence)
        if self.sample_observer is not None:
            self.sample_observer(frame.source_seconds, frame.image.shape, detections)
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
            self.startup_preview = None
            self.recent_results.append(monotonic())
            self.skipped += skipped
            self.timing.complete(generation=frame.generation, received=frame.received, skipped=skipped,
                                 analysis_seconds=scan_seconds, optional_passes=optional_passes)
            if detector.review_candidates:
                self.last_review = {"count": len(detector.review_candidates), "source_seconds": frame.source_seconds,
                                    "received": now}
            self.last_result = {
                "jpeg": preview, "preview_source_seconds": preview_time, "preview_counts": preview_counts,
                "preview_tracks": preview_tracks,
                "preview_sequence": preview_sequence,
                "boundary_counts": boundary_counts,
                "status": status, "reason": reason,
                "degraded": bad_frames >= 3, "source_seconds": frame.source_seconds,
                "brightness": detector.quality.brightness, "contrast": detector.quality.contrast,
                "frame_to_result_ms": round((monotonic() - frame.received) * 1000, 1),
                "crop_passes": detector.crop_count, "review_passes": detector.review_passes,
                "explanation": trace,
            }
    return "STOPPED"
