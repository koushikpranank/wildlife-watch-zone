"""python scripts/run_image.py samples/test.jpg"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.pipeline import process_image  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python scripts/run_image.py <image path>")
        raise SystemExit(1)
    res = process_image(sys.argv[1])
    print(json.dumps({k: v for k, v in res.items() if k != "detections"}, indent=2))
    for d in res["detections"]:
        print(f"  {d['cls']:<12} {d['raw_label']:<10} {d['confidence']:.2f}  {d['box']}")
