"""Load config.yaml."""
from copy import deepcopy
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
COCO_PROFILE = {
    "weights": "yolov8n.pt",
    "class_map": {"human": ["person"], "livestock": ["cow", "sheep", "horse", "dog", "cat"],
                  "wild_animal": ["elephant", "bear", "zebra", "giraffe"]},
}


def model_profiles(cfg):
    return {"COCO": COCO_PROFILE, **cfg.get("model_profiles", {})}


def apply_model_profile(cfg, name):
    profiles = model_profiles(cfg)
    if name not in profiles:
        raise ValueError(f"Unknown model profile: {name}")
    profile = profiles[name]
    weights = profile.get("weights")
    classes = profile.get("class_map")
    if (not isinstance(weights, str) or Path(weights).suffix.lower() not in {".pt", ".onnx"}
            or not isinstance(classes, dict) or not classes
            or set(classes) - set(COCO_PROFILE["class_map"])
            or any(not isinstance(labels, list) or any(not isinstance(label, str) for label in labels)
                   for labels in classes.values())):
        raise ValueError("A model profile needs .pt or .onnx weights and an exact class map.")
    if name != "COCO":
        weights = str(resolve(cfg, weights))
        if not Path(weights).is_file():
            raise ValueError(f"Weights for model profile {name} are missing.")
    cfg["detector"]["weights"] = weights
    cfg["class_map"] = deepcopy(classes)


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(ROOT)
    if profile := cfg.get("model_profile"):
        apply_model_profile(cfg, profile)
    if weights := os.environ.get("WATCH_ZONE_WEIGHTS"):
        cfg["detector"]["weights"] = weights
    if weights := os.environ.get("WATCH_ZONE_NIGHT_WEIGHTS"):
        cfg["live"]["night_review_weights"] = weights
    return cfg


def resolve(cfg, rel):
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_root"]) / p
