"""Run configured camera feeds concurrently, with one supervised process per feed."""

import argparse
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
from time import sleep
from uuid import uuid4

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import apply_model_profile, load_config  # noqa: E402
from src.headless import monitor  # noqa: E402
from src.live_capture import VideoSource  # noqa: E402
from src.live_profiles import PRESETS, apply_preset  # noqa: E402


def load_feeds(path):
    with path.open(encoding="utf-8") as handle:
        entries = yaml.safe_load(handle)
    if not isinstance(entries, dict) or not isinstance(entries.get("feeds"), list) or not entries["feeds"]:
        raise ValueError("List one or more feeds under the feeds key.")
    feeds = []
    names = set()
    for entry in entries["feeds"]:
        if not isinstance(entry, dict):
            raise ValueError("Each feed needs a name and a source.")
        name = entry.get("name", "")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
                or name.casefold() in names):
            raise ValueError("Use unique feed names with letters, numbers, underscores or hyphens.")
        names.add(name.casefold())
        available = {"rtsp_env", "webcam", "replay"} & entry.keys()
        if len(available) != 1:
            raise ValueError(f"{name} needs one rtsp_env, webcam, or replay source.")
        kind = available.pop()
        value = entry[kind]
        if kind == "rtsp_env":
            if not isinstance(value, str):
                raise ValueError(f"{name} needs an RTSP environment variable name.")
            source = VideoSource.rtsp(os.environ.get(value, ""))
        elif kind == "webcam":
            if type(value) is not int:
                raise ValueError(f"{name} needs a webcam index.")
            source = VideoSource.webcam(value)
        else:
            source = VideoSource.replay(path.parent / value)
        cfg = load_config(path.parent / entry["config"] if entry.get("config") else None)
        if profile := entry.get("profile"):
            if profile not in PRESETS:
                raise ValueError(f"Unknown performance profile for {name}.")
            apply_preset(cfg, profile)
        if profile := entry.get("model_profile"):
            apply_model_profile(cfg, profile)
        feeds.append((name, source, cfg))
    return feeds


def run_feed(source, cfg, output, seconds, interval, stopping):
    try:
        result = monitor(source, cfg, output, seconds=seconds, interval=interval, stopping=stopping)
    except Exception as exc:
        # Library errors can contain camera URLs and credentials.
        output.mkdir(parents=True, exist_ok=True)
        (output / "error.txt").write_text(type(exc).__name__ + "\n", encoding="utf-8")
        raise SystemExit(1) from None
    if result["state"] == "ERROR" or not result["worker_stopped"] or not result["analyzed"]:
        raise SystemExit(1)


def check_admission(feed_count, max_feeds):
    if max_feeds is not None and feed_count > max_feeds:
        raise ValueError(f"Requested {feed_count} feeds. This host is configured for at most {max_feeds}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML feed list")
    parser.add_argument("--output", type=Path, default=Path("outputs/feeds"))
    parser.add_argument("--seconds", type=float, help="Optional run duration for each feed")
    parser.add_argument("--interval", type=float, default=1.0, help="Telemetry interval in seconds")
    parser.add_argument("--max-feeds", type=int, help="Operator-measured maximum concurrent feeds on this host")
    args = parser.parse_args()
    if any(not isfinite(v) or v <= 0 for v in (args.seconds, args.interval) if v is not None):
        parser.error("Seconds and interval must be positive.")
    if args.max_feeds is not None and args.max_feeds < 1:
        parser.error("The maximum feed count must be positive.")
    try:
        feeds = load_feeds(args.config)
        check_admission(len(feeds), args.max_feeds)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    output = args.output.resolve() / uuid4().hex[:12]
    ctx = mp.get_context("spawn")
    stopping = ctx.Event()
    processes = []
    failed = False
    print(f"Feed reports: {output}", flush=True)
    try:
        for name, source, cfg in feeds:
            child = ctx.Process(name=name, target=run_feed,
                                args=(source, cfg, output / name, args.seconds, args.interval, stopping))
            child.start()
            processes.append(child)
        pending = processes[:]
        while pending:
            active = []
            for child in pending:
                if child.exitcode is None:
                    active.append(child)
                else:
                    child.join()
                    failed |= child.exitcode != 0
                    print(f"{child.name}: exit {child.exitcode}", flush=True)
            pending = active
            if pending:
                sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        for child in processes:
            child.join(timeout=12)
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
