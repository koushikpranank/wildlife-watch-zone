"""Build the Open Images portion of the research pilot from published CSVs."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import random
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


CLASSES = {"Cattle": (0, "cow"), "Sheep": (1, "sheep"), "Person": (2, "person")}
SEED = 42
SOURCE_COLUMNS = ["split", "file", "source", "image_id", "license", "author", "original_page"]


def load_candidates(box_file, source_file, class_ids):
    boxes = defaultdict(list)
    excluded = set()
    with box_file.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = class_ids.get(row["LabelName"])
            if label is None:
                continue
            key = row["ImageID"]
            if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                excluded.add(key)
                continue
            xmin, ymin, xmax, ymax = (float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax"))
            if 0 <= xmin < xmax <= 1 and 0 <= ymin < ymax <= 1:
                boxes[key].append((label, (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin))
    with source_file.open(newline="") as handle:
        sources = {
            row["ImageID"]: row for row in csv.DictReader(handle)
            if row["ImageID"] in boxes and row["ImageID"] not in excluded
            and row["Rotation"] in ("", "0", "0.0")
            and "creativecommons.org/licenses/by/" in row["License"]
        }
    return boxes, sources


def select_images(sources, boxes, quotas, used, randomizer):
    for label, count in enumerate(quotas):
        choices = sorted(key for key in sources if key not in used and any(box[0] == label for box in boxes[key]))
        for key in randomizer.sample(choices, count):
            used.add(key)
            yield key


def save_sample(root, split, source_split, key, boxes, metadata):
    url = f"https://open-images-dataset.s3.amazonaws.com/{source_split}/{key}.jpg"
    image_path = root / "images" / split / f"{key}.jpg"
    label_path = root / "labels" / split / f"{key}.txt"
    if not image_path.exists() or not label_path.exists():
        request = Request(url, headers={"User-Agent": "WIDSResearchPilot/1.0"})
        with urlopen(request, timeout=30) as response:
            content = response.read()
        with Image.open(BytesIO(content)) as source:
            frame = ImageOps.exif_transpose(source).convert("RGB")
        frame.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        frame.save(image_path, quality=90)
        label_text = "\n".join(f"{label} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for label, x, y, w, h in boxes)
        label_path.write_text(label_text + "\n")
    return dict(zip(SOURCE_COLUMNS, (split, str(image_path.relative_to(root)), url, key,
                                     metadata["License"], metadata["Author"], metadata["OriginalLandingURL"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Directory containing the Open Images metadata CSVs")
    parser.add_argument("dataset", type=Path, help="Output dataset directory")
    parser.add_argument("--extra-train", type=int, nargs=3, default=(0, 0, 0),
                        metavar=("COW", "SHEEP", "PERSON"), help="Expand training without changing validation or test IDs")
    args = parser.parse_args()
    with (args.metadata / "classes.csv").open(newline="") as handle:
        class_ids = {key: CLASSES[name][0] for key, name in csv.reader(handle) if name in CLASSES}
    assert len(class_ids) == len(CLASSES), "Missing Open Images class definitions"
    validation_boxes, validation_sources = load_candidates(args.metadata / "open-val.csv", args.metadata / "val-sources.csv", class_ids)
    test_boxes, test_sources = load_candidates(args.metadata / "open-test.csv", args.metadata / "test-sources.csv", class_ids)
    splits = [
        ("train", "validation", (24, 18, 18), validation_boxes, validation_sources),
        ("val", "validation", (8, 8, 8), validation_boxes, validation_sources),
        ("test", "test", (12, 12, 12), test_boxes, test_sources),
    ]
    if any(args.extra_train):
        splits.append(("train", "validation", args.extra_train, validation_boxes, validation_sources))
    rng = random.Random(SEED)
    used = set()
    manifest = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, source_split, quotas, boxes, sources in splits:
            for folder in ("images", "labels"):
                (args.dataset / folder / split).mkdir(parents=True, exist_ok=True)
            work = [pool.submit(save_sample, args.dataset, split, source_split, key, boxes[key], sources[key])
                    for key in select_images(sources, boxes, quotas, used, rng)]
            manifest.extend(task.result() for task in work)
            print(f"{split}: {len(work)} images", flush=True)
    with (args.dataset / "open-images-manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    main()
