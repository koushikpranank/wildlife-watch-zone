"""Prepare a grouped bear/deer pilot from the ENA24 public detection annotations."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageChops, ImageStat

ANNOTATIONS = "https://storage.googleapis.com/public-datasets-lila/ena24/ena24_public.json"
IMAGES = "https://storage.googleapis.com/public-datasets-lila/ena24/images"
LABELS = {"American Black Bear": 0, "White_Tailed_Deer": 1}
# The public annotations omit site and sequence IDs. Keep contiguous ID blocks
# intact and leave a guard band at the training/validation block edges.
VALIDATION_STARTS = {1830, 6030, 9170, 9470}
VALIDATION_WIDTH = 100
GUARD_BAND = 12


def read_url(url):
    request = Request(url, headers={"User-Agent": "WildlifeWatchZoneNightPilot/1.0"})
    with urlopen(request, timeout=40) as response:
        return response.read()


def split_for(number):
    if any(start <= number < start + VALIDATION_WIDTH for start in VALIDATION_STARTS):
        return "val"
    if any(start - GUARD_BAND <= number < start + VALIDATION_WIDTH + GUARD_BAND
           for start in VALIDATION_STARTS):
        return None
    return "train"


def selection(metadata):
    names = {item["id"]: item["name"] for item in metadata["categories"]}
    by_image = defaultdict(list)
    for annotation in metadata["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    buckets = defaultdict(list)
    for item in metadata["images"]:
        image_id = item["id"]
        group = int(image_id) // 100
        split = split_for(int(image_id))
        if split is None or not by_image[image_id]:
            continue
        width, height = item["width"], item["height"]
        boxes = []
        for annotation in by_image[image_id]:
            name = names[annotation["category_id"]]
            if name not in LABELS:
                continue
            x, y, w, h = annotation["bbox"]
            left, top = max(0, x) / width, max(0, y) / height
            right, bottom = min(width, x + w) / width, min(height, y + h) / height
            if right > left and bottom > top:
                boxes.append((LABELS[name], (left + right) / 2, (top + bottom) / 2, right - left, bottom - top))
        # Reserve part of every available group for tiny subjects.
        scale = "small" if boxes and min(w * h for _, _, _, w, h in boxes) <= 0.025 else "other"
        label = min((box[0] for box in boxes), default=-1)
        if label == -1:
            # Near-consecutive source frames can be redundant. Select background
            # examples from several annotated species and retain empty targets only.
            if split != "train" or group % 3:
                continue
        buckets[(split, label, group, scale)].append((item, split, boxes))
    chosen = []
    for (split, label, group, scale), entries in sorted(buckets.items()):
        entries.sort(key=lambda row: sha256(("42:" + row[0]["id"]).encode()).digest())
        limit = (14 if label == 0 else 23) if scale == "other" else 20
        if label == -1:
            limit = 3
        if split == "val":
            limit = 13
        chosen.extend(entries[:limit])
    return chosen


def save(root, row):
    image, split, boxes = row
    image_id = image["id"]
    url = f"{IMAGES}/{image_id}.jpg"
    path = root / "images" / split / f"ena-{image_id}.jpg"
    with Image.open(path if path.exists() else BytesIO(read_url(url))) as source:
        if source.size != (image["width"], image["height"]) and not path.exists():
            raise ValueError(f"Source image {image_id} does not match annotation dimensions.")
        frame = source.convert("RGB")
    if not path.exists():
        frame.thumbnail((960, 960), Image.Resampling.LANCZOS)
        frame.save(path, quality=90)
    probe = frame.resize((64, 64))
    red, green, blue = probe.split()
    chroma = (ImageStat.Stat(ImageChops.difference(red, green)).mean[0]
              + ImageStat.Stat(ImageChops.difference(green, blue)).mean[0]) / 2
    label_path = root / "labels" / split / f"ena-{image_id}.txt"
    label_path.write_text("".join(f"{k} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for k, x, y, w, h in boxes))
    return {"split": split, "id": image_id, "url": url, "boxes": len(boxes),
            "bear": sum(b[0] == 0 for b in boxes), "deer": sum(b[0] == 1 for b in boxes),
            "small_boxes": sum(b[3] * b[4] <= 0.025 for b in boxes),
            "low_chroma_proxy": round(chroma, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    root = args.dataset.resolve()
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
    data = args.annotations.read_bytes() if args.annotations else read_url(ANNOTATIONS)
    subset = selection(json.loads(data))
    with ThreadPoolExecutor(max_workers=12) as pool:
        manifest = list(pool.map(lambda row: save(root, row), subset))
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0])
        writer.writeheader()
        writer.writerows(manifest)
    (root / "dataset.yaml").write_text(
        "path: " + json.dumps(root.as_posix()) + "\ntrain: images/train\nval: images/val\n"
        "names:\n  0: bear\n  1: deer\n", encoding="utf-8")
    print(f"{len(manifest)} images. ENA24 annotations SHA-256: {sha256(data).hexdigest()}", flush=True)
    for split in ("train", "val"):
        rows = [row for row in manifest if row["split"] == split]
        print(split, len(rows), {k: sum(r[k] for r in rows) for k in ("bear", "deer", "small_boxes")},
              "low-chroma:", sum(r["low_chroma_proxy"] < 3 for r in rows), flush=True)


if __name__ == "__main__":
    main()
