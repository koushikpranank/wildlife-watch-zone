"""A paced, bounded-memory replay trial used by benchmark_windows."""

from collections import Counter
from contextlib import contextmanager, nullcontext
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryFile
from threading import Condition, Event, Thread
from time import monotonic
from types import SimpleNamespace

from scripts.replay_reporting import negative_report, score_negative
from scripts.windows_benchmark_resources import ProcessSamples


LATENCIES = ("normal_speed_replay_latency", "simulated_live_capture_delay", "simulated_live_end_to_end")


def sample_indices(fps, target_fps, count=None):
    """Select the same source-time frame grid as the crossing evaluator."""
    index = sample = 0
    while count is None or index < count:
        seconds = index / fps
        if seconds >= sample / target_fps:
            yield index
            sample = max(sample + 1, int(seconds * target_fps) + 1)
        index += 1


class PacedCapture:
    """Pace video at 1× speed and retain one pending selected frame."""

    def __init__(self, capture, fps, target_fps, frame_limit=None):
        self.capture, self.fps, self.target_fps = capture, fps, target_fps
        self.frame_limit = frame_limit
        self.pending = None
        self.ready = Condition()
        self.stop, self.done = Event(), Event()
        self.thread = Thread(target=self._read, daemon=True)
        self.error = None
        self.decoded = self.selected = 0

    def _read(self):
        indices = sample_indices(self.fps, self.target_fps)
        next_index = next(indices)
        start = monotonic()
        try:
            while not self.stop.is_set() and (self.frame_limit is None or self.decoded < self.frame_limit):
                index = self.decoded
                due = start + index / self.fps
                if self.stop.wait(max(0.0, due - monotonic())):
                    break
                ok, image = self.capture.read()
                if not ok:
                    break
                self.decoded += 1
                if index == next_index:
                    packet = (index / self.fps, image, due, monotonic())
                    self.selected += 1
                    next_index = next(indices)
                    with self.ready:
                        self.pending = packet
                        self.ready.notify()
        except Exception as error:
            self.error = error
        finally:
            with self.ready:
                self.done.set()
                self.ready.notify()

    def __iter__(self):
        self.thread.start()
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.pending is not None or self.done.is_set())
                    if self.pending is None:
                        break
                    packet, self.pending = self.pending, None
                yield packet
            if self.error is not None:
                raise self.error
        finally:
            self.stop.set()
            self.thread.join()


def _video_info(cv2, capture, clip):
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = clip.get("frame_count") or capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not isfinite(fps) or fps <= 0 or not isfinite(count) or count < 1:
        raise ValueError("The recording needs a valid nominal FPS and frame count.")
    raw_fourcc = capture.get(cv2.CAP_PROP_FOURCC)
    fourcc = int(raw_fourcc) if isfinite(raw_fourcc) else 0
    codec = "".join(chr((fourcc >> (8 * shift)) & 255) for shift in range(4)).strip("\0 ")
    width, height = (int(capture.get(field)) for field in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    return {"source_fps": fps, "expected_frame_count": round(count),
            "input_resolution": [width, height], "video_codec": codec or None,
            "capture_backend": capture.getBackendName()}


@contextmanager
def _open_capture(cv2, path):
    thread_property = getattr(cv2, "CAP_PROP_N_THREADS", None)
    capture = None
    decoder_threads = None
    try:
        if thread_property is not None:
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [thread_property, 1])
            if capture.isOpened():
                decoder_threads = int(capture.get(thread_property)) or None
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {path}.")
        yield capture, decoder_threads
    finally:
        if capture is not None:
            capture.release()


def _setup(request, boundary):
    from src.config import COCO_PROFILE, load_config
    from src.live_profiles import apply_preset

    settings, clip = request["settings"], request["clip"]
    cfg = load_config()
    apply_preset(cfg, settings["profile"])
    cfg["class_map"] = COCO_PROFILE["class_map"]
    cfg["detector"].update(weights=settings["weights"], threads=settings["ort_intra_op_threads"], device="cpu")
    live = cfg["live"]
    live.update(boundary_mode="polygon", boundary_points=boundary.points, boundary_arming=settings["boundary_arming"],
                boundary_groups=clip.get("groups", ["livestock", "wild_animal"]),
                specialist_threads=settings["ort_intra_op_threads"])
    live.pop("ir_fence_weights", None)
    return cfg


def _replay(request, capture, video, cfg, boundary, samples):
    from scripts.crossing_experiment import build_auxiliary, make_tracker, observe, scan_trigger, trace_sample
    from scripts.crossing_metrics import matched_exit_delays_ms, score_session
    from src.classes import HUMAN
    from src.live_detector import measure_quality
    from src.onnx_detector import OnnxDetector
    from src.scan_budget import ScanBudget, periodic_deadlines
    from src.zone import WatchZone

    settings, clip = request["settings"], request["clip"]
    fps, count = video["source_fps"], video["expected_frame_count"]
    frame_limit = settings.get("max_frames")
    if frame_limit is not None:
        count = min(count, frame_limit)
    live = cfg["live"]
    target_fps = live["sample_fps"]
    zone = WatchZone(**cfg["watch_zone"])
    infrared = clip["lighting_mode"] == "ir"
    cap = settings["max_aux_scans_per_hour"] if request["schedule"] != "coco_only" else 0
    frame_times = (index / fps * 1000 for index in sample_indices(fps, target_fps, count))
    budget = ScanBudget(request["schedule"], cap, periodic_deadlines(frame_times, cap))
    detector = OnnxDetector(cfg, image_size=live["image_size"])
    coco_labels = {label for labels in cfg["class_map"].values() for label in labels}
    if len(detector.names) != 80 or not coco_labels <= set(detector.names.values()):
        raise ValueError("The primary ONNX export must use the COCO 80-class vocabulary.")
    auxiliary = (build_auxiliary(SimpleNamespace(night_specialist=Path(settings["aux_weights"]),
                                                 specialist_size=settings["specialist_size"]), cfg, infrared)
                 if cap else None)
    tracker = make_tracker(cfg, boundary, "current")
    fence_buffer = live.get("experiment_fence_buffer", live.get("boundary_margin", 0.015))
    confidence = live.get("specialist_uncertain_confidence", 0.70)
    startup_seconds = monotonic() - request["started_at"]

    capture = PacedCapture(capture, fps, target_fps, frame_limit=count if frame_limit is not None else None)
    histograms: dict[str, Counter[int]] = {name: Counter() for name in LATENCIES}
    analyzed = alert_count = 0
    alerts: list[dict] = []
    reference = clip.get("reference") if frame_limit is None else None
    negative_reference = clip.get("negative_reference", reference) if frame_limit is None else None
    if reference is not None and any(event["first_outside_s"] > count / fps for event in reference["events"]):
        raise ValueError("A labeled crossing is outside the decoded recording's timeline.")
    trace_file = (TemporaryFile(mode="w+t", encoding="utf-8")
                  if reference is not None and reference["tracks"] else nullcontext())
    with trace_file as trace:
        samples.begin_replay()
        for seconds, image, due, received in capture:
            height, width = image.shape[:2]
            sample = {"seconds": seconds, "frame_size": [width, height],
                      "degraded": measure_quality(image, zone).degraded, "detections": detector.detect(image)}
            trigger = (scan_trigger(sample, tracker, fence_buffer, confidence, infrared)
                       if request["schedule"] == "selective_recheck" and cap else None)
            if auxiliary is not None and budget.claim(seconds * 1000, trigger):
                sample["detections"] = auxiliary(image, sample["detections"])
            detections, exits = observe(tracker, sample, sample["detections"])
            finished = monotonic()
            for name, elapsed in zip(LATENCIES, (finished - received, received - due, finished - due),
                                     strict=True):
                histograms[name][round(elapsed * 1000)] += 1
            analyzed += 1
            animal_exits = [row for row in exits if row["cls"] != HUMAN]
            alert_count += len(animal_exits)
            if reference is not None or negative_reference is not None:
                alerts.extend({"status": "ANIMAL EXIT", "source_seconds": seconds, "track_id": row["track_id"]}
                              for row in animal_exits)
            if trace is not None:
                trace.write(json.dumps(trace_sample({**sample, "frame_index": round(seconds * fps)}, detections)) + "\n")
        telemetry = samples.finish_replay()
        if capture.decoded != count or not analyzed:
            raise ValueError(f"Incomplete replay: decoded {capture.decoded}/{count} frames, analyzed {analyzed}.")
        if reference is not None:
            if trace is not None:
                trace.seek(0)
            accuracy = score_session({**reference, "duration_s": count / fps},
                                     map(json.loads, trace) if trace is not None else (), alerts,
                                     max_delay=settings["max_alert_delay"], fence_buffer=fence_buffer)
            accuracy = {**{key: accuracy[key] for key in
                           ("matched_exits", "false_alerts", "fence_id_switches", "latency_median_ms", "latency_p95_ms")},
                        "matched_exit_delays_ms": matched_exit_delays_ms(accuracy["alarms"]),
                        "missed_exits": len(accuracy["missed_exits"])}
        else:
            accuracy = None

    return {
        **video, **telemetry, "target_sampling_fps": target_fps,
        "replay_frame_limit": frame_limit,
        "primary_detector_input_px": live["image_size"], "ort_intra_op_threads": cfg["detector"]["threads"],
        "startup_seconds": startup_seconds, "decoded_frames": capture.decoded, "selected_frames": capture.selected,
        "analyzed_frames": analyzed, "dropped_frames": capture.selected - analyzed,
        "skipped_by_sampling": capture.decoded - capture.selected, "camera_seconds": count / fps,
        "aux_scans_used": budget.used, "exit_alert_count": alert_count, "accuracy": accuracy,
        **(score_negative({**negative_reference, "duration_s": count / fps}, alerts)
           if negative_reference is not None else negative_report(0, 0)),
        "latency_histograms_ms": histograms,
    }


def run_worker(request, response):
    def abort(rss_mb):
        # The supervisor still gets a structured failure if the limit is hit inside ORT.
        response.write_text(json.dumps({"status": "memory_guard", "guard_rss_mb": rss_mb}), encoding="utf-8")
        os._exit(75)

    settings = request["settings"]
    request["started_at"] = monotonic()
    samples = ProcessSamples(settings["telemetry_interval_ms"] / 1000, settings["max_memory_mb"], abort)
    samples.start()
    try:
        import cv2
        import onnxruntime

        from src.boundary import Boundary

        cv2.setNumThreads(1)
        boundary = Boundary(request["clip"]["boundary"])
        cfg = _setup(request, boundary)
        with _open_capture(cv2, Path(request["clip"]["path"])) as (capture, decoder_threads):
            video = _video_info(cv2, capture, request["clip"])
            result = _replay(request, capture, video, cfg, boundary, samples)
        response.write_text(json.dumps({**result, "status": "ok", "peak_rss_mb": samples.finish(),
                                        "decoder_threads": decoder_threads, "opencv_version": cv2.__version__,
                                        "onnxruntime_version": onnxruntime.__version__}), encoding="utf-8")
        return 0
    except Exception as error:
        response.write_text(json.dumps({"status": "error", "error": str(error)}), encoding="utf-8")
        return 1
    finally:
        samples.close()
