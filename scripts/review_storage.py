"""Inspect app-owned run sizes to plan retention without changing files."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re


def inventory(root):
    runs = []
    for area, digits in (("live", 12), ("dashboard", 32)):
        directory = root / area
        if directory.is_symlink() or not directory.is_dir():
            continue
        for run in sorted(directory.iterdir()):
            if run.is_symlink() or not run.is_dir() or not re.fullmatch(rf"[0-9a-f]{{{digits}}}", run.name):
                continue
            sizes = Counter()
            for folder, _, files in os.walk(run, followlinks=False):
                for filename in files:
                    target = Path(folder) / filename
                    try:
                        if not target.is_symlink() and target.is_file():
                            sizes[target.suffix.lower() or "(none)"] += target.stat().st_size
                    except FileNotFoundError:
                        # Upload inputs may disappear when a job completes.
                        continue
            runs.append({"run": f"{area}/{run.name}", "bytes": sizes.total(),
                         "bytes_by_extension": dict(sizes)})
    return {"total_bytes": sum(row["bytes"] for row in runs),
            "runs": sorted(runs, key=lambda row: (-row["bytes"], row["run"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="The logging output directory")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("Choose an existing output directory.")
    print(json.dumps(inventory(args.root), indent=2))


if __name__ == "__main__":
    main()
