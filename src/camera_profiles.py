"""Local camera settings with server-assigned stream references."""

import json
import os
from tempfile import NamedTemporaryFile
from threading import Lock
import re
from pathlib import Path

from .config import resolve


def rtsp_sources(cfg):
    sources = cfg.get("camera_profiles", {}).get("rtsp_sources", {})
    if not isinstance(sources, dict) or any(
        not isinstance(label, str) or not label or len(label) > 100
        or not isinstance(env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env)
        for label, env in sources.items()
    ):
        raise ValueError("Configure named camera sources with environment variable references.")
    return sources


def rtsp_url(cfg, label):
    env = rtsp_sources(cfg).get(label)
    url = os.environ.get(env, "") if env else ""
    if not url:
        raise ValueError("The configured camera source is unavailable.")
    return url


class CameraProfileStore:
    def __init__(self):
        self.lock = Lock()

    @staticmethod
    def path(cfg):
        return resolve(cfg, cfg["logging"]["out_dir"]) / "camera-profiles.json"

    def _read(self, cfg):
        path = self.path(cfg)
        if not path.is_file():
            return {}
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, dict) or any(not isinstance(row, dict) for row in rows.values()):
            raise ValueError("The local profile file is invalid.")
        return {name: {key: value for key, value in row.items() if key != "rtsp"}
                for name, row in rows.items()}

    def list(self, cfg):
        with self.lock:
            return self._read(cfg)

    def save(self, cfg, name, options):
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
            raise ValueError("Enter a camera profile name of up to 80 characters.")
        if options.get("rtsp_source") and options["rtsp_source"] not in rtsp_sources(cfg):
            raise ValueError("Select a configured camera source.")
        record = {key: value for key, value in options.items() if key != "rtsp"}
        with self.lock:
            profiles = self._read(cfg)
            if name.strip() not in profiles and len(profiles) >= 100:
                raise ValueError("This server has reached its 100-profile limit.")
            profiles[name.strip()] = record
            path = self.path(cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
                    draft = Path(file.name)
                    json.dump(profiles, file, indent=2)
                draft.replace(path)
            finally:
                if "draft" in locals():
                    draft.unlink(missing_ok=True)
        return profiles
