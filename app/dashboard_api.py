"""Local React dashboard API. Run one process on the camera host."""

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from shutil import copyfileobj
from threading import Lock, Thread
from typing import Literal
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.boundary import Boundary
from src.config import ROOT, load_config, resolve
from src.live import FENCE_ALERTS, LiveSession
from src.live_capture import VideoSource
from src.live_profiles import apply_preset
from src.pipeline import process_image, process_video
from src.reference import reference_image
from src.zone import WatchZone

MAX_UPLOAD = 150 * 1024 * 1024
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm"}
LOGGER = logging.getLogger(__name__)


class Options(BaseModel):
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
    profile: Literal["Low power", "Balanced"] = "Low power"
    groups: list[Literal["human", "livestock", "wild_animal"]] = Field(
        default_factory=lambda: ["livestock", "wild_animal"], max_length=3)


def parse_options(payload):
    try:
        return Options.model_validate_json(payload)
    except ValidationError as exc:
        fields = ", ".join(sorted({str(error["loc"][0]) if error["loc"] else "options"
                                   for error in exc.errors()}))
        raise HTTPException(422, f"Check these settings: {fields}.") from exc


def config_for(options, *, live=False):
    cfg = load_config()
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
        if options.detail:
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


def source_for(options, upload, folder):
    if options.source == "rtsp":
        return VideoSource.rtsp(options.rtsp)
    if options.source == "replay":
        return VideoSource.replay(store_upload(upload, folder, VIDEO_TYPES))
    return VideoSource.webcam(options.index)


@dataclass
class Job:
    id: str
    state: str = "analyzing"
    progress: float = 0
    result: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    error: str = ""


def create_app():
    lock = Lock()
    jobs = {}
    session = None
    static = ROOT / "frontend" / "dist"

    @asynccontextmanager
    async def lifespan(_):
        yield
        if session is not None:
            session.stop()
            session.thread.join(timeout=6)

    api = FastAPI(title="Wildlife Watch Zone", lifespan=lifespan)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @api.middleware("http")
    async def local_request(request: Request, call_next):
        if request.method == "POST":
            if request.headers.get("x-watch-zone-request") != "1":
                return JSONResponse({"detail": "Use the local dashboard to change settings."}, status_code=403)
            if request.headers.get("content-type", "").startswith("multipart/"):
                length = request.headers.get("content-length", "")
                if not length.isdecimal() or int(length) > MAX_UPLOAD + 65536:
                    return JSONResponse({"detail": "Upload a media file up to 150 MiB."}, status_code=413)
        return await call_next(request)

    def check_idle():
        if any(job.state == "analyzing" for job in jobs.values()) or (session is not None and session.running()):
            raise HTTPException(409, "Stop the feed or wait for the current analysis to finish.")

    def analyze(job, path, cfg, options, video):
        def progress(value):
            with lock:
                job.progress = value
        info, files, error = {}, {}, ""
        try:
            if video:
                result = process_video(path, cfg, out_dir=path.parent, max_seconds=options.max_seconds,
                                       progress=progress, detail=options.detail, retain_rows=False,
                                       timeline_limit=300)
            else:
                result = process_image(path, cfg, out_dir=path.parent, detail=options.detail, probe=options.probe)
            files = {"media": result["annotated_path"], "explanation": result["explanation_path"],
                     "activity": result["log_path"]}
            if result.get("sensitivity_path"):
                files["sensitivity"] = result["sensitivity_path"]
            info = {key: result[key] for key in (
                "status", "reason", "explanation", "frames_processed", "analyzed_fps", "video_mime",
                "wildlife_events", "wildlife_event_count", "fence_events", "fence_event_count", "last_explanation",
            ) if key in result}
            info.update({key + "_url": f"/api/jobs/{job.id}/files/{key}" for key in files})
        except Exception as exc:
            LOGGER.exception("Offline dashboard job %s failed", job.id)
            error = (str(exc).replace(str(path), "the uploaded file") if isinstance(exc, ValueError)
                     else "Analysis could not complete. Check the media, model weights and runtime.")
        try:
            path.unlink(missing_ok=True)
        except OSError:
            LOGGER.exception("Could not remove the input for dashboard job %s", job.id)
        with lock:
            if error:
                job.state, job.error = "error", error
            else:
                job.state, job.progress, job.result, job.files = "complete", 1, info, files

    @api.post("/api/jobs/{mode}", status_code=202)
    def start_job(mode: Literal["photo", "video"], media: UploadFile = File(), payload: str = Form("{}")):
        options = parse_options(payload)
        with lock:
            check_idle()
            try:
                cfg = config_for(options)
                job = Job(uuid4().hex)
                folder = resolve(cfg, cfg["logging"]["out_dir"]) / "dashboard" / job.id
                cfg["logging"]["event_log"] = str(folder / "activity.csv")
                path = store_upload(media, folder, VIDEO_TYPES if mode == "video" else PHOTO_TYPES)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if len(jobs) >= 32:
                jobs.pop(next(iter(jobs)))
            jobs[job.id] = job
            Thread(target=analyze, args=(job, path, cfg, options, mode == "video"), daemon=True).start()
        return {"id": job.id}

    @api.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(404, "Analysis was not found.")
            return {"id": job.id, "state": job.state, "progress": job.progress,
                    "error": job.error, "result": job.result}

    @api.get("/api/jobs/{job_id}/files/{kind}")
    def artifact(job_id: str, kind: str):
        with lock:
            job = jobs.get(job_id)
            path = job.files.get(kind) if job else None
        if path is None:
            raise HTTPException(404, "That result is unavailable.")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @api.get("/api/jobs/{job_id}/sample")
    def sample(job_id: str, at: float = Query(ge=0, le=86400)):
        with lock:
            job = jobs.get(job_id)
            path = job.files.get("explanation") if job else None
        if path is None or Path(path).suffix != ".jsonl":
            raise HTTPException(404, "Recording samples are unavailable.")
        previous = None
        with open(path, encoding="utf-8") as log:
            for line in log:
                item = json.loads(line)
                if item["source_seconds"] > at + 0.001:
                    return previous or item
                previous = item
        return previous

    @api.post("/api/live/reference")
    def load_reference(payload: str = Form("{}"), media: UploadFile | None = File(None)):
        options = parse_options(payload)
        with lock:
            check_idle()
            cfg = load_config()
            folder = resolve(cfg, cfg["logging"]["out_dir"]) / "dashboard" / "reference" / uuid4().hex
            try:
                source = source_for(options, media, folder)
                image = reference_image(source, cfg["live"]["timeout_ms"])
            except (OSError, ValueError, cv2.error) as exc:
                message = str(exc) if isinstance(exc, ValueError) else "Could not read the camera."
                raise HTTPException(422, message) from exc
            finally:
                if folder.is_dir():
                    for path in folder.iterdir():
                        path.unlink()
                    folder.rmdir()
        return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.post("/api/live/start", status_code=202)
    def start_live(payload: str = Form("{}"), media: UploadFile | None = File(None)):
        nonlocal session
        options = parse_options(payload)
        with lock:
            check_idle()
            path = None
            try:
                cfg = config_for(options, live=True)
                folder = resolve(cfg, cfg["logging"]["out_dir"]) / "dashboard" / "replay" / uuid4().hex
                source = source_for(options, media, folder)
                if source.kind == "replay":
                    path = Path(source.target)
                worker = LiveSession(source, cfg, cleanup=path.unlink if path else None)
                worker.start()
                session = worker
            except (ValueError, OSError) as exc:
                if path:
                    path.unlink(missing_ok=True)
                message = str(exc) if isinstance(exc, ValueError) else "The live worker could not start."
                raise HTTPException(422, message) from exc
        return {"state": "STARTING"}

    @api.post("/api/live/stop")
    def stop_live():
        with lock:
            if session:
                session.stop()
        return {"state": "STOPPING"}

    @api.get("/api/live")
    def live_state():
        if (worker := session) is None:
            return {"state": "IDLE", "running": False, "alerts": []}
        snap = worker.snapshot()
        last = snap["last_result"]
        version = last.get("preview_sequence") if last.pop("jpeg", None) else None
        if snap.pop("startup_preview", None):
            version = "startup"
        snap.pop("boundary_guide", None)
        snap.pop("last_review", None)
        snap["preview_url"] = (f"/api/live/preview?frame={worker.output.name}-{version}"
                               if version is not None else None)
        snap["alerts"] = [{key: row[key] for key in
                           ("event_id", "status", "reason", "timestamp_utc", "source_seconds", "track_id")}
                          for row in snap["alerts"]]
        return snap

    @api.get("/api/live/preview")
    def live_preview():
        if (worker := session) is not None:
            snap = worker.snapshot()
            image = snap["last_result"].get("jpeg") or snap["startup_preview"]
            if image:
                return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        raise HTTPException(404, "There is no camera preview yet.")

    @api.get("/api/live/alerts/{event_id}/{kind}")
    def event_file(event_id: str, kind: Literal["explanation", "image"]):
        worker = session
        if worker is None or not any(row["event_id"] == event_id for row in worker.snapshot()["alerts"]):
            raise HTTPException(404, "The alert is no longer in the recent list.")
        extension = ".json" if kind == "explanation" else ".jpg"
        path = worker.output / (event_id + extension)
        if not path.is_file():
            raise HTTPException(404, "This alert has no saved image.")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @api.get("/api/live/alerts.csv")
    def live_alerts():
        worker = session
        if worker is None or not (path := worker.output / "alerts.csv").is_file():
            raise HTTPException(404, "No alerts have been recorded.")
        return FileResponse(path, filename="alerts.csv")

    if (static / "index.html").is_file():
        api.mount("/", StaticFiles(directory=static, html=True), name="dashboard")
    return api


app = create_app()
