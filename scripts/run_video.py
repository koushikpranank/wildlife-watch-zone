"""python scripts/run_video.py samples/test.mp4 [max_seconds]"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.pipeline import process_video  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python scripts/run_video.py <video path> [max seconds]")
        raise SystemExit(1)
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else None
    res = process_video(sys.argv[1], max_seconds=limit)
    print(f"frames processed : {res['frames_processed']}")
    print(f"annotated video  : {res['annotated_path']}")
    print(f"event log        : {res['log_path']}")
    print(f"wildlife events  : {len(res['wildlife_events'])}")
    for event in res["wildlife_events"]:
        print(f"  {event['first_seen_s']:.2f}s to {event['last_seen_s']:.2f}s"
              f"  person seen: {'yes' if event['person_seen'] else 'no'}")
