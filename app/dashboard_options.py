"""Dashboard controls, model selection and local media uploads."""

from pathlib import Path
from shutil import copyfileobj
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.boundary import Boundary
from src.camera_profiles import rtsp_url
from src.config import apply_model_profile, load_config
from src.live_settings import FENCE_ALERTS
from src.live_capture import VideoSource
from src.live_profiles import apply_preset
from src.zone import WatchZone


MAX_UPLOAD = 150 * 1024 * 1024
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm"}


class Options(BaseModel):
    model_config = ConfigDict(protected_namespaces=("model_validate", "model_dump"))
    detail: bool = False
    probe: bool = False
    boundary: list[tuple[float, float]] = Field(default_factory=list, max_length=16)
    watch_zone: tuple[float, float, float, float] | None = None
    arming: Literal["strict", "adaptive"] = "strict"
    max_seconds: int = Field(default=0, ge=0, le=900)
    sample_fps: float = Field(default=5, ge=1, le=30)
    source: Literal["webcam", "rtsp", "replay"] = "webcam"
    index: int = Field(default=0, ge=0, le=99)
    rtsp: str = Field(default="", max_length=2048)
    rtsp_source: str | None = Field(default=None, max_length=100)
    profile: Literal["Low power", "Balanced"] = "Low power"
    live_sample_fps: float | None = Field(default=None, ge=1, le=15)
    detector_confidence: float | None = Field(default=None, ge=0.05, le=1)
    accept_confidence: float | None = Field(default=None, ge=0.05, le=1)
    model_profile: str | None = Field(default=None, max_length=100)
    track_detail: bool = False
    groups: list[Literal["human", "livestock", "wild_animal"]] = Field(
        default_factory=lambda: ["human", "livestock", "wild_animal"], max_length=3)


def parse_options(payload):
    try:
        return Options.model_validate_json(payload)
    except ValidationError as exc:
        fields = ", ".join(sorted({str(error["loc"][0]) if error["loc"] else "options"
                                   for error in exc.errors()}))
        raise HTTPException(422, f"Check these settings: {fields}.") from exc


def config_for(options, *, live=False, cfg=None):
    cfg = cfg if cfg is not None else load_config()
    cfg["detector"]["device"] = "cpu"
    if options.watch_zone:
        zone = WatchZone(*options.watch_zone)
        cfg["watch_zone"] = {key: getattr(zone, key) for key in ("left", "top", "right", "bottom")}
    if options.boundary:
        if not options.groups:
            raise ValueError("Select at least one fence tracking group.")
        boundary = Boundary(options.boundary)
        cfg["live"].update(boundary_mode="polygon", boundary_points=boundary.points,
                           boundary_arming=options.arming, boundary_groups=options.groups)
        cfg["live"]["alert_statuses"] += list(FENCE_ALERTS)
    else:
        cfg["live"]["boundary_mode"] = "off"
    if live:
        apply_preset(cfg, options.profile)
        if options.model_profile:
            apply_model_profile(cfg, options.model_profile)
        if options.live_sample_fps is not None:
            cfg["live"]["sample_fps"] = options.live_sample_fps
        if options.detector_confidence is not None:
            cfg["detector"]["confidence"] = options.detector_confidence
        if options.accept_confidence is not None:
            cfg["decision"]["accept_confidence"] = options.accept_confidence
        if options.track_detail:
            if not options.boundary:
                raise ValueError("Draw a fence before enabling detail scans near uncertain tracks.")
            cfg["live"]["crop_mode"] = "track"
        elif options.detail:
            cfg["live"].update(crop_mode="adaptive", detail_scan="grid")
        else:
            cfg["live"]["crop_mode"] = "off"
    else:
        cfg["decision"]["sample_fps"] = options.sample_fps
    return cfg


def store_upload(upload, folder, types):
    filename = Path((upload.filename or "").replace("\\", "/")).name if upload else ""
    suffix = Path(filename).suffix.lower()
    if suffix not in types:
        raise ValueError("Choose a supported media file.")
    if upload.size is not None and upload.size > MAX_UPLOAD:
        raise ValueError("The media file exceeds 150 MiB.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("input" + suffix)
    with path.open("wb") as handle:
        copyfileobj(upload.file, handle, length=1024 * 1024)
    return path


def source_for(options, upload, folder, cfg=None):
    if options.source == "rtsp":
        if options.rtsp_source:
            return VideoSource.rtsp(rtsp_url(cfg if cfg is not None else load_config(), options.rtsp_source))
        return VideoSource.rtsp(options.rtsp)
    if options.source == "replay":
        return VideoSource.replay(store_upload(upload, folder, VIDEO_TYPES))
    return VideoSource.webcam(options.index)
