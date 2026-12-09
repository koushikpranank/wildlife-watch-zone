"""Compare detector weights on the same held-out YOLO-format images."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO


CLASSES = ("cow", "sheep", "person")


def intersection_over_union(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union else 0.0


def load_labels(label_path, dimensions):
    height, width = dimensions
    labels = defaultdict(list)
    for line in label_path.read_text().splitlines():
        label, x, y, w, h = map(float, line.split())
        labels[CLASSES[int(label)]].append(((x - w / 2) * width, (y - h / 2) * height,
                                             (x + w / 2) * width, (y + h / 2) * height))
    return labels


def score_class(truth, predictions, confidence):
    total = sum(len(boxes) for boxes in truth.values())
    used = defaultdict(set)
    n_true = n_fixed = n_fixed_true = 0
    precision_recall = []
    for rank, (score, image_path, box) in enumerate(sorted(predictions, reverse=True), start=1):
        best_iou, match = max(
            ((intersection_over_union(box, candidate), index)
             for index, candidate in enumerate(truth[image_path]) if index not in used[image_path]),
            default=(0, -1),
        )
        correct = best_iou >= 0.5
        if correct:
            used[image_path].add(match)
            n_true += 1
        if score >= confidence:
            n_fixed += 1
            n_fixed_true += int(correct)
        precision_recall.append((n_true / rank, n_true / total if total else 0.0))
    ap = sum(max((p for p, r in precision_recall if r >= level / 100), default=0)
             for level in range(101)) / 101
    return {
        "ground_truth": total, "true_positives": n_fixed_true,
        "false_positives": n_fixed - n_fixed_true, "missed": total - n_fixed_true,
        "precision": n_fixed_true / n_fixed if n_fixed else 0.0,
        "recall": n_fixed_true / total if total else 0.0, "ap50": ap,
    }


def evaluate(weights, root, split, image_size, confidence):
    model = YOLO(weights)
    predictions = {label: [] for label in CLASSES}
    truth = {label: defaultdict(list) for label in CLASSES}
    image_dir = root / "images" / split
    for result in model.predict(source=str(image_dir), stream=True, imgsz=image_size, device="cpu",
                                iou=0.45, conf=0.001, verbose=False):
        path = Path(result.path)
        boxes = load_labels(root / "labels" / split / f"{path.stem}.txt", result.orig_shape)
        for label in CLASSES:
            truth[label][path.name] = boxes[label]
        for box, score, class_id in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            name = result.names[int(class_id)]
            if name in predictions:
                predictions[name].append((score, path.name, box))
    return {label: score_class(truth[label], predictions[label], confidence) for label in CLASSES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True, nargs=2, metavar=("NAME", "WEIGHTS"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.45)
    args = parser.parse_args()
    rows = []
    for model_name, weights in args.model:
        scores = evaluate(weights, args.dataset, args.split, args.imgsz, args.confidence)
        for label, metrics in scores.items():
            row = dict(model=model_name, split=args.split, image_size=args.imgsz,
                       confidence=args.confidence, label=label, **metrics)
            print(row, flush=True)
            rows.append(row)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
