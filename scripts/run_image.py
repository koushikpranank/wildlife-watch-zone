"""python scripts/run_image.py samples/test.jpg"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.pipeline import process_image  # noqa: E402
from src.config import load_config  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a photo and save decision evidence.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--detail", action="store_true", help="Scan overlapping tiles for small subjects.")
    parser.add_argument("--probe", action="store_true", help="Measure sensitivity of the best animal box to masking.")
    args = parser.parse_args()
    res = process_image(args.image, cfg=load_config(args.config), out_dir=args.out,
                        detail=args.detail, probe=args.probe)
    print(json.dumps({k: v for k, v in res.items() if k not in {"detections", "explanation"}}, indent=2))
    for d in res["detections"]:
        print(f"  {d['cls']:<12} {d['raw_label']:<10} {d['confidence']:.2f}  {d['box']}")
