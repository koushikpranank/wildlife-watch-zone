"""Observable evidence behind decisions and an optional detector sensitivity test."""

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .classes import CLASSES, HUMAN
from .confirm import detection_threshold
from .live_detector import overlap


def decision_trace(detections, confirmed, status, reason, zone, confirmer, frame_shape):
    height, width = frame_shape[:2]
    boxes = []
    for detection in detections:
        x1, _, x2, y2 = detection["box"]
        group = detection["cls"]
        threshold = detection_threshold(detection, confirmer.tc, confirmer.specialist_tc)
        accepted = (detection["in_zone"] and not detection.get("fence_only") and detection["confidence"] >= threshold
                    and group in CLASSES)
        boxes.append({
            "label": detection["raw_label"], "group": group,
            "score": detection["confidence"], "box_px": detection["box"],
            "zone_anchor_px": [(x1 + x2) / 2, y2], "in_zone": detection["in_zone"],
            "supports_zone_rule": accepted,
            "pass": detection.get("pass", "full_frame"),
            "track_id": detection.get("track_id"), "fence": detection.get("fence_trace"),
        })
    return {
        "schema_version": 1, "status": status, "reason": reason,
        "image_size_px": [width, height], "watch_zone": asdict(zone),
        "score_threshold": confirmer.tc, "window_frames": confirmer.buffer.maxlen,
        "samples": len(confirmer.buffer),
        "groups": {group: {"votes": votes, "required": 1 if group == HUMAN else confirmer.k,
                           "present_now": any(box["group"] == group and box["supports_zone_rule"] for box in boxes),
                           "confirmed": group in confirmed}
                   for group, votes in confirmer.counts().items()},
        "detections": boxes,
    }


def tracker_events(detections, exits):
    return [
        {"status": "PERSON IN FENCE", "track_id": item["track_id"], "label": item["raw_label"],
         "evidence": item["fence_trace"]}
        for item in detections if item["cls"] == HUMAN and item.get("boundary_entered")
    ] + [
        {"status": "PERSON EXIT" if item["cls"] == HUMAN else "ANIMAL EXIT",
         "track_id": item["track_id"], "label": item["raw_label"], "evidence": item["fence_trace"]}
        for item in exits
    ]


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def occlusion_probe(frame, detector, detection):
    """Mask a 3×3 grid within one box and look for the same label near the box."""
    height, width = frame.shape[:2]
    ox, oy, right, bottom = detection.get("pass_region", (0, 0, width, height))
    source = frame[oy:bottom, ox:right]
    x1, y1, x2, y2 = detection["box"]
    original_box = (x1 - ox, y1 - oy, x2 - ox, y2 - oy)
    box = (max(0, original_box[0]), max(0, original_box[1]),
           min(right, x2) - ox, min(bottom, y2) - oy)
    if min(box[2] - box[0], box[3] - box[1]) < 6:
        raise ValueError("This box is too small for a 3×3 sensitivity test.")
    size = detection.get("pass_input_size")
    xs = np.linspace(box[0], box[2], 4, dtype=int)
    ys = np.linspace(box[1], box[3], 4, dtype=int)
    pixels = source[box[1]:box[3], box[0]:box[2]]
    neutral = tuple(int(channel) for channel in pixels.mean(axis=(0, 1)))
    overlay = frame.copy()
    results = []
    for top, lower in zip(ys[:-1], ys[1:]):
        for left, upper in zip(xs[:-1], xs[1:]):
            masked = source.copy()
            masked[top:lower, left:upper] = neutral
            predictions = detector.detect(masked, image_size=size) if size else detector.detect(masked)
            score = max((p["confidence"] for p in predictions
                         if p["raw_label"] == detection["raw_label"] and overlap(p["box"], original_box) >= 0.30),
                        default=None)
            drop = None if score is None else detection["confidence"] - score
            region = [int(left + ox), int(top + oy), int(upper + ox), int(lower + oy)]
            results.append({"region_px": region, "matched_score": score, "score_drop": drop})
            a, b, c, d = region
            color = np.full_like(overlay[b:d, a:c], (26, 111, 235) if score is None else (35, 67, 225))
            strength = 0.8 if drop is None else max(0.0, min(0.75, drop))
            overlay[b:d, a:c] = cv2.addWeighted(overlay[b:d, a:c], 1 - strength, color, strength, 0)
            cv2.rectangle(overlay, (a, b), (c, d), (225, 225, 225), 1)
    return ({
        "method": "occlusion_sensitivity", "label": detection["raw_label"],
        "box_px": detection["box"], "baseline_score": detection["confidence"],
        "pass": detection.get("pass", "full_frame"), "match_minimum_iou": 0.30,
        "cells": results,
    }, overlay)
