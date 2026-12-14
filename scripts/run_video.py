"""python scripts/run_video.py samples/test.mp4 [max_seconds]"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.pipeline import process_video  # noqa: E402
from src.config import load_config  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a recording and save the decision timeline.")
    parser.add_argument("video", type=Path)
    parser.add_argument("max_seconds", type=float, nargs="?", help="Stop after this video time.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sample-fps", type=float)
    parser.add_argument("--detail", action="store_true", help="Scan overlapping tiles in every analyzed sample.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.sample_fps is not None:
        cfg["decision"]["sample_fps"] = args.sample_fps
    res = process_video(args.video, cfg=cfg, out_dir=args.out, max_seconds=args.max_seconds,
                        detail=args.detail, retain_rows=False)
    print(f"frames processed : {res['frames_processed']}")
    print(f"annotated video  : {res['annotated_path']}")
    print(f"event log        : {res['log_path']}")
    print(f"explanation log  : {res['explanation_path']}")
    print(f"sampled frames/s : {res['analyzed_fps']:.2f}")
    print(f"fence events     : {len(res['fence_events'])}")
    print(f"wildlife events  : {len(res['wildlife_events'])}")
    for event in res["wildlife_events"]:
        print(f"  {event['first_seen_s']:.2f}s to {event['last_seen_s']:.2f}s"
              f"  person seen: {'yes' if event['person_seen'] else 'no'}")
