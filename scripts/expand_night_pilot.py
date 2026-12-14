"""Add independent Andean bears and small Open Images deer to a night pilot."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copytree
from urllib.error import URLError
from urllib.parse import quote
from zipfile import ZipFile

from PIL import Image

from prepare_night_pilot import read_url
from prepare_research_pilot import load_candidates, save_sample

WCS_IMAGES = "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped"
WCS_VALIDATION_LOCATION = "3902"


def load_andean(archive):
    with ZipFile(archive) as z:
        data = json.load(z.open("wcs_20220205_bboxes_with_classes.json"))
    category = next(c["id"] for c in data["categories"] if c["name"].lower() == "tremarctos ornatus")
    targets = defaultdict(list)
    for item in data["annotations"]:
        if item["category_id"] == category and item.get("bbox") and not item.get("sequence_level_annotation"):
            targets[item["image_id"]].append(item["bbox"])
    return [(item, targets[item["id"]]) for item in data["images"]
            if item["id"] in targets and item["country_code"] == "bol" and not item.get("corrupt")]


def save_andean(root, row):
    info, pixel_boxes = row
    split = "val" if info["location"] == WCS_VALIDATION_LOCATION else "train"
    url = f'{WCS_IMAGES}/{quote(info["file_name"])}'
    key = "wcs-" + info["id"]
    path = root / "images" / split / (key + ".jpg")
    if not path.exists():
        with Image.open(BytesIO(read_url(url))) as source:
            if source.size != (info["width"], info["height"]):
                raise ValueError(f"WCS image {key} does not match its annotation dimensions.")
            frame = source.convert("RGB")
        frame.thumbnail((960, 960), Image.Resampling.LANCZOS)
        frame.save(path, quality=90)
    boxes = []
    for x, y, w, h in pixel_boxes:
        left, top = max(0, x) / info["width"], max(0, y) / info["height"]
        right = min(info["width"], x + w) / info["width"]
        bottom = min(info["height"], y + h) / info["height"]
        if right > left and bottom > top:
            boxes.append(((left + right) / 2, (top + bottom) / 2, right - left, bottom - top))
    (root / "labels" / split / (key + ".txt")).write_text(
        "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes), encoding="utf-8")
    return {"split": split, "id": key, "url": url, "boxes": len(boxes),
            "small_boxes": sum(w * h <= .025 for _, _, w, h in boxes)}


def select_deer(metadata):
    with (metadata / "classes.csv").open(newline="", encoding="utf-8") as handle:
        label = next(class_id for class_id, name in csv.reader(handle) if name == "Deer")
    groups = {True: [], False: []}
    for suffix, source_split in (("val", "validation"), ("test", "test")):
        boxes, sources = load_candidates(metadata / f"open-{suffix}.csv",
                                         metadata / f"{suffix}-sources.csv", {label: 1})
        for key, source in sources.items():
            area = min(b[3] * b[4] for b in boxes[key])
            groups[area <= .06].append((source_split, key, boxes[key], source))
    for small, limit in ((True, 90), (False, 45)):
        yield from sorted(groups[small], key=lambda row: sha256(("42:" + row[1]).encode()).digest())[:limit]


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fetch_deer(folder, source, key, boxes, info):
    for _ in range(2):
        try:
            return save_sample(folder, "train", source, key, boxes, info), None
        except (URLError, TimeoutError) as error:
            failure = {"split": source, "image_id": key, "error": str(error)}
    return None, failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ena24", type=Path, help="Existing dataset from prepare_night_pilot.py")
    parser.add_argument("wcs", type=Path, help="wcs_20220205_bboxes_with_classes.zip")
    parser.add_argument("open_images", type=Path, help="Published CSVs, named as in prepare_research_pilot.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = args.output.resolve()
    if args.ena24.resolve() == folder:
        parser.error("Choose a separate output folder for the expanded dataset.")
    copytree(args.ena24, folder, dirs_exist_ok=True, ignore=lambda _path, names: {
        name for name in names if name.endswith(".cache")
    })
    andean = load_andean(args.wcs)
    deer = list(select_deer(args.open_images))
    if not andean or not deer:
        raise ValueError("The source annotations did not contain the expected trainable classes.")
    with ThreadPoolExecutor(max_workers=12) as pool:
        bear_future = [pool.submit(save_andean, folder, row) for row in andean]
        deer_future = [pool.submit(fetch_deer, folder, source, key, boxes, info)
                       for source, key, boxes, info in deer]
        bears = [future.result() for future in bear_future]
        downloads = [future.result() for future in deer_future]
    deer_rows = [row for row, _ in downloads if row is not None]
    excluded = [failure for _, failure in downloads if failure is not None]
    if not deer_rows:
        raise OSError("The selected Open Images files could not be downloaded.")
    (folder / "dataset.yaml").write_text(
        "path: " + json.dumps(folder.as_posix()) + "\ntrain: images/train\nval: images/val\n"
        "names:\n  0: bear\n  1: deer\n", encoding="utf-8")
    (folder / "download-failures.json").write_text(json.dumps(excluded, indent=2) + "\n", encoding="utf-8")
    save_csv(folder / "wcs-manifest.csv", bears)
    save_csv(folder / "open-images-manifest.csv", deer_rows)
    print(f'Added {sum(row["split"] == "train" for row in bears)} train and '
          f'{sum(row["split"] == "val" for row in bears)} validation Andean bear images, '
          f'plus {len(deer_rows)} Open Images deer training images ({len(excluded)} unavailable).', flush=True)


if __name__ == "__main__":
    main()
