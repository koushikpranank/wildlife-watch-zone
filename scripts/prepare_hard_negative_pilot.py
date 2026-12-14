"""Add held-out-source cattle negatives and other-camera IR deer frames to a YOLO dataset."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import shutil
from zipfile import ZipFile

import cv2


def _link_tree(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name.endswith(".cache"):
            continue
        target = destination / item.name
        if target.exists():
            continue
        try:
            os.link(item, target)
        except OSError:
            shutil.copy2(item, target)


def _cattle_frames(archive, output, *, seed, per_category):
    rng = random.Random(seed)
    with ZipFile(archive) as bundle:
        groups = defaultdict(list)
        for line in bundle.read("CattleBehaviours6/train.txt").decode().splitlines():
            relative, _ = line.split()
            groups[Path(relative).parent.name].append(relative)
        count = 0
        for category, paths in sorted(groups.items()):
            for relative in rng.sample(paths, min(per_category, len(paths))):
                temp = output / "_video_tmp" / relative
                temp.parent.mkdir(parents=True, exist_ok=True)
                temp.write_bytes(bundle.read("CattleBehaviours6/" + relative))
                capture = cv2.VideoCapture(str(temp))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                index = max(0, frame_count // 2)
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                capture.release()
                temp.unlink(missing_ok=True)
                if not ok:
                    raise ValueError(f"Unable to decode cattle training clip {relative}.")
                name = f"cattle-{category}-{Path(relative).stem}"
                if not cv2.imwrite(str(output / "images" / "train" / f"{name}.jpg"), frame):
                    raise OSError(f"Unable to write hard-negative frame {name}.")
                (output / "labels" / "train" / f"{name}.txt").write_text("", encoding="utf-8")
                count += 1
        return count


def _mammalps_frames(video_dir, annotation_dir, output, *, frame_step):
    count = 0
    for annotation in sorted(annotation_dir.glob("*.json")):
        video = video_dir / f"{annotation.stem}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Missing paired training video {video}.")
        metadata = json.loads(annotation.read_text(encoding="utf-8"))
        capture = cv2.VideoCapture(str(video))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if len(metadata.get("frames", [])) != frame_count or width <= 0 or height <= 0:
            raise ValueError(f"Video and dense annotations do not align for {video.name}.")
        for index in range(0, frame_count, frame_step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Unable to decode {video.name} frame {index}.")
            boxes = []
            for detection in metadata["frames"][index].get("detections", []):
                species = detection.get("attributes", {}).get("Species", "")
                if species not in {"red_deer", "roe_deer", "bear"}:
                    continue
                x1, y1, x2, y2 = detection["bbox"]
                class_id = 0 if species == "bear" else 1
                boxes.append((class_id, x1, y1, x2, y2))
            name = f"mammalps-{annotation.stem}-{index:05d}"
            if not cv2.imwrite(str(output / "images" / "train" / f"{name}.jpg"), frame):
                raise OSError(f"Unable to write IR frame {name}.")
            lines = []
            for class_id, x1, y1, x2, y2 in boxes:
                center_x, center_y = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                box_width, box_height = (x2 - x1) / width, (y2 - y1) / height
                lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")
            (output / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            count += 1
        capture.release()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_dataset", type=Path, help="Existing expanded bear/deer YOLO dataset")
    parser.add_argument("cattle_archive", type=Path, help="CattleBehaviours6.zip")
    parser.add_argument("mammalps_videos", type=Path, help="Training-only MammAlps videos by basename")
    parser.add_argument("mammalps_annotations", type=Path, help="Matching training-only dense JSON files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=140)
    parser.add_argument("--cattle-per-category", type=int, default=5)
    parser.add_argument("--deer-frame-step", type=int, default=15, help="Sample every N frames at 30 fps")
    args = parser.parse_args()
    if args.cattle_per_category < 1 or args.deer_frame_step < 1:
        parser.error("Sampling values must be positive.")
    output = args.output.resolve()
    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        _link_tree(args.base_dataset / "images" / split, output / "images" / split)
        _link_tree(args.base_dataset / "labels" / split, output / "labels" / split)
    cattle = _cattle_frames(args.cattle_archive, output, seed=args.seed,
                            per_category=args.cattle_per_category)
    deer = _mammalps_frames(args.mammalps_videos, args.mammalps_annotations, output,
                            frame_step=args.deer_frame_step)
    shutil.rmtree(output / "_video_tmp", ignore_errors=True)
    yaml = (f'path: "{output.as_posix()}"\ntrain: images/train\nval: images/val\n'
            "names:\n  0: bear\n  1: deer\n")
    (output / "dataset.yaml").write_text(yaml, encoding="utf-8")
    (output / "hard-negative-manifest.json").write_text(json.dumps({
        "base_dataset": str(args.base_dataset.resolve()),
        "cattle_source": "CattleBehaviours6 training split",
        "cattle_hard_negative_frames": cattle,
        "mammalps_source": "MammAlps training split, S2/C1 and S3/C2",
        "mammalps_training_videos": sorted(path.name for path in args.mammalps_annotations.glob("*.json")),
        "mammalps_frames": deer,
        "deer_frame_step": args.deer_frame_step,
        "seed": args.seed,
        "test_partition_used_for_training": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {cattle} cattle negatives and {deer} other-camera IR frames in {output}.")


if __name__ == "__main__":
    main()
