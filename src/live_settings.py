"""Live alert contracts and settings validation."""

from math import isfinite

from .classes import HUMAN, LIVESTOCK, WILD
from .config import resolve
from .live_detector import DETAIL_SCANS
from .specialist import SPECIALIST_POLICIES


OFFLINE = "CAMERA OFFLINE"
DEGRADED = "DEGRADED VIEW"
EXIT = "ANIMAL EXIT"
PERSON_IN_FENCE = "PERSON IN FENCE"
PERSON_EXIT = "PERSON EXIT"
FENCE_ALERTS = (EXIT, PERSON_IN_FENCE, PERSON_EXIT)
EXTERNAL_ALERT_TYPES = ("WILDLIFE", "WILDLIFE + PERSON", "PERSON", "LIVESTOCK", *FENCE_ALERTS)
ALERT_TYPES = (*EXTERNAL_ALERT_TYPES, OFFLINE, DEGRADED)
ALERT_FIELDS = (
    "event_id", "timestamp_utc", "frame_received_utc", "source", "source_seconds",
    "status", "reason", "watch_zone", "model", "frame_to_alert_ms", "evidence", "entry_evidence",
    "exit_evidence", "track_id", "exit_boundary", "clip_index",
)


def validate_alert_rules(settings):
    cooldown = settings.get("cooldown_seconds")
    if type(cooldown) not in (int, float) or not isfinite(cooldown) or cooldown < 0:
        raise ValueError("Alert cooldown must be zero or more seconds. Check live.cooldown_seconds in config.yaml.")
    statuses = settings.get("alert_statuses")
    if not isinstance(statuses, (list, tuple)) or any(not isinstance(status, str) for status in statuses):
        raise ValueError("Alert types must be a list of names. Check live.alert_statuses in config.yaml.")
    names = list(dict.fromkeys(" ".join(status.upper().split()) for status in statuses))
    if unknown := [status for status in names if status not in ALERT_TYPES]:
        labels = ", ".join(repr(status) for status in unknown)
        raise ValueError(f"Unknown alert types ({labels}). Check live.alert_statuses in config.yaml.")
    return names


def validate_live_settings(cfg, settings):
    if not all(settings[key] > 0 for key in (
        "sample_fps", "max_crop_fps", "probe_seconds", "stale_seconds", "timeout_ms", "reconnect_seconds",
    )):
        raise ValueError("Live rates, buffer age, and reconnect settings must be positive.")
    if settings["crop_mode"] not in {"off", "fixed", "adaptive", "track"}:
        raise ValueError("Choose off, fixed, adaptive, or track crop processing.")
    if settings.get("track_association", "motion") not in {"motion", "iou"}:
        raise ValueError("Choose motion or IoU track association.")
    for key in ("image_size", "crop_size"):
        if settings[key] < 32 or settings[key] % 32:
            raise ValueError("Live image sizes must be positive multiples of 32.")
    settings["alert_statuses"] = validate_alert_rules(settings)
    if (settings.get("night_review_mode", "auto") not in {"off", "auto", "infrared"}
            or settings.get("night_review_seconds", 2) <= 0):
        raise ValueError("Invalid night review mode or interval.")
    if settings.get("specialist_weights"):
        specialist = resolve(cfg, settings["specialist_weights"])
        size = settings.get("specialist_size", 832)
        if (specialist.suffix.lower() != ".onnx" or not specialist.is_file()
                or settings.get("specialist_policy", "adaptive") not in SPECIALIST_POLICIES
                or type(size) is not int or not 32 <= size <= 960 or size % 32):
            raise ValueError("Use an installed ONNX specialist, a valid policy, and a multiple of 32 up to 960.")
        if settings.get("specialist_policy") == "fence" and settings.get("ir_fence_weights"):
            infrared = resolve(cfg, settings["ir_fence_weights"])
            if infrared.suffix.lower() != ".onnx" or not infrared.is_file():
                raise ValueError("Install an ONNX animal detector for live.ir_fence_weights.")
    if (settings.get("boundary_mode", "off") not in {"off", "watch_zone", "polygon"}
            or settings.get("boundary_arming", "strict") not in {"strict", "adaptive"}
            or not 0 <= settings.get("boundary_early_confidence", 0.70) <= 1
            or not 0 < settings.get("boundary_approach_margin", 0.15) <= 0.5
            or not set(settings.get("boundary_groups", [LIVESTOCK])) <= {HUMAN, LIVESTOCK, WILD}
            or settings.get("person_boundary_anchor", "center") not in {"center", "feet"}
            or not 0 <= settings.get("boundary_margin", 0.015) <= 0.10):
        raise ValueError("Invalid animal boundary settings.")
    alpha = settings.get("boundary_anchor_alpha", 1.0)
    if (type(alpha) not in (int, float) or not 0.5 <= alpha <= 1
            or any(type(settings.get(key, False)) is not bool
                   for key in ("boundary_short_exit", "boundary_possible_exit"))):
        raise ValueError("Use a boundary anchor alpha from 0.5 to 1 and boolean crossing options.")
    if (not 320 <= settings.get("preview_width", 960) <= 1920
            or settings.get("preview_fps", settings["sample_fps"]) <= 0
            or settings.get("detail_tiles", 1) not in (1, 2)
            or settings.get("overlay", "boxes") not in {"boxes", "markers"}):
        raise ValueError("Invalid live preview or detail settings.")
    grid = settings.get("detail_grid", (2, 2))
    sizes = settings.get("detail_crop_sizes", (384, settings["crop_size"]))
    if (settings.get("detail_scan", "legacy") not in DETAIL_SCANS
            or not 0 <= settings.get("detail_overlap", 0.25) <= 0.5
            or len(grid) != 2 or any(type(n) is not int or not 1 <= n <= 4 for n in grid)
            or len(sizes) != 2 or any(type(size) is not int or not 32 <= size <= 960 or size % 32
                                      for size in sizes)):
        raise ValueError("Invalid detail grid, overlap, or image sizes.")
