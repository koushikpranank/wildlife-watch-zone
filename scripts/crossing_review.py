"""Compare crossing runs and export an event triage report as Markdown and CSV."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

PROFILES = {
    "motion-full": ("motion", "off"),
    "motion-track-crops": ("motion", "track"),
    "iou-full": ("iou", "off"),
}
FACETS = {
    "daylight": ("daylight", "day rgb", "daytime", "day color"),
    "infrared": ("infrared", " ir", "ir ", "night ir"),
    "distance": ("distant", "distance", "small"),
    "overlap": ("overlap", "occlu"),
    "blur": ("blur",),
}


def facets(conditions):
    tags = " " + " ".join(conditions).lower() + " "
    return [facet for facet, patterns in FACETS.items() if any(pattern in tags for pattern in patterns)]


def condition_exposure(sessions, references):
    seconds, exits = Counter(), Counter()
    for session in sessions:
        reference = references.get(session["session"])
        if reference is None:
            continue
        for tag in facets(reference.get("conditions", [])) or ["condition unspecified"]:
            seconds[tag] += reference["duration_s"]
            exits[tag] += len(reference["events"])
    return {tag: (round(value, 3), exits[tag]) for tag, value in seconds.items()}


def report(runs, output, references=None):
    heading = [
        "# Crossing review", "",
        "The table scores each run against the same hand-labeled exits. The event diagnoses are suggestions for review.",
        "", "| Run | Exits found | Missed | False alarms/hour | ID switches | Median delay (s) | CPU (% of one core) | Peak RAM (MiB) | Detail passes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cases = []
    for name, summary in runs.items():
        run = summary["models"]["candidate"]
        metrics, runtime = run["metrics"], run["runtime_summary"]
        heading.append(
            f"| {name} | {metrics['matched_exits']} | {metrics['missed_exits']} | {metrics['false_alarms_per_camera_hour']} "
            f"| {metrics['identity_switches']} | {metrics['median_delay_s'] if metrics['median_delay_s'] is not None else '—'} "
            f"| {runtime['cpu_one_core_pct']} | {runtime['sampled_peak_rss_mib']} "
            f"| {sum(row['runtime']['detail_passes'] for row in run['sessions'])} |"
        )
        for session in run["sessions"]:
            for item in session["metrics"]["event_review"]:
                case = {"run": name, "site": session["site"], "session": session["session"], "outcome": item["outcome"],
                        "seconds": item.get("first_outside_s", item.get("source_seconds")), "animal": item["animal"],
                        "likely_cause": item["likely_cause"], "conditions": ", ".join(item["conditions"])}
                cases.append((case, facets(item["conditions"])))
    columns = ["run", "site", "session", "outcome", "seconds", "animal", "likely_cause", "conditions"]
    with (output / "event-review.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(case for case, _ in cases)

    heading.extend(["", "## Errors by condition and animal", "",
                    "Conditions can overlap. These are counts, with complete exposure reported in each run's summary.", "",
                    "| Run | Slice | Missed exits | Unmatched alarms |", "|---|---|---:|---:|"])
    counts = Counter((row["run"], key, row["outcome"]) for row, tags in cases
                     for key in [*(tags or ["condition unspecified"]), "animal · " + row["animal"]])
    for variant, key in sorted({(variant, key) for variant, key, _ in counts}):
        heading.append(f"| {variant} | {key} | {counts[variant, key, 'missed_exit']} | {counts[variant, key, 'unmatched_alarm']} |")
    if references:
        heading.extend(["", "## Labeled exposure by session condition", "",
                        "Tags apply to the full clip. A clip can contribute to more than one row.", "",
                        "| Run | Slice | Camera seconds | Labeled exits |", "|---|---|---:|---:|"])
        for name, summary in runs.items():
            run = summary["models"]["candidate"]
            exposure = condition_exposure(run["sessions"], references)
            for tag, (seconds, exits) in sorted(exposure.items()):
                heading.append(f"| {name} | {tag} | {seconds} | {exits} |")
    heading.extend(["", "## Event review", "",
                    "| Run | Session | Time (s) | Animal | Outcome | Likely cause |",
                    "|---|---|---:|---|---|---|"])
    for row, _ in cases:
        values = [str(row[key]).replace("|", "&#124;").replace("\n", " ")
                  for key in ("run", "session", "seconds", "animal", "outcome", "likely_cause")]
        heading.append("| " + " | ".join(values) + " |")
    heading.extend(["", "Review the recording around each timestamp before assigning a cause. An unmatched alarm outside "
                    "verified empty periods may be an unlabeled crossing or an identity mismatch. See the per-run summary "
                    "and sample traces for evidence."])
    (output / "REVIEW.md").write_text("\n".join(heading) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--profile", choices=("Low power", "Balanced"), default="Low power")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name, (tracker, crop) in PROFILES.items():
        destination = args.output / name
        command = [sys.executable, str(Path(__file__).with_name("evaluate_crossings.py")),
                   str(args.manifest), str(args.media), "--model", f"candidate={args.weights}",
                   "--tracker", tracker, "--crop-mode", crop, "--profile", args.profile,
                   "--output", str(destination)]
        for session in args.session:
            command.extend(("--session", session))
        subprocess.run(command, check=True)
        runs[name] = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report(runs, args.output, {row["id"]: row for row in manifest["sessions"]})
    print(args.output / "REVIEW.md")


if __name__ == "__main__":
    main()
