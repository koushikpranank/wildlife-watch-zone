"""Load config.yaml."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if weights := os.environ.get("WATCH_ZONE_WEIGHTS"):
        cfg["detector"]["weights"] = weights
    if weights := os.environ.get("WATCH_ZONE_NIGHT_WEIGHTS"):
        cfg["live"]["night_review_weights"] = weights
    cfg["_root"] = str(ROOT)
    return cfg


def resolve(cfg, rel):
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_root"]) / p
