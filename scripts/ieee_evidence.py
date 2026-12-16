"""Read and pool measured evidence for the IEEE artifact generator."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

from scripts.benchmark_windows import percentile_ms
from scripts.replay_reporting import negative_report


HOUR = 3600


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object.")
    return data


def number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def count(value):
    return type(value) is int and value >= 0


@dataclass
class ReplayEvidence:
    path: Path
    report: dict
    manifests: dict
    clips: dict

    @classmethod
    def read(cls, path, manifests_dir=None):
        report = read_object(path)
        if not isinstance(report.get("trials"), list):
            raise ValueError(f"{path}: expected benchmark trial rows.")
        source = report.get("manifest")
        manifest = manifests_dir / "holdout.json" if manifests_dir else Path(source) if source else None
        manifests = {}
        for split in ("holdout", "tuning"):
            expected = report.get("manifest_sha256" if split == "holdout" else "tuning_manifest_sha256")
            candidate = manifest if split == "holdout" else manifest.with_name("tuning.json") if manifest else None
            if not (candidate and expected and candidate.is_file()):
                continue
            if sha256(candidate) != expected:
                raise ValueError(f"{candidate}: SHA-256 differs from {path}.")
            payload = read_object(candidate)
            rows = payload.get("sessions")
            if not isinstance(rows, list):
                raise ValueError(f"{candidate}: expected sessions.")
            manifests[split] = candidate, payload

        sites = {split: {row["camera_site_id"].casefold() for row in data["sessions"]}
                 for split, (_, data) in manifests.items()}
        overlap = sites.get("tuning", set()) & sites.get("holdout", set())
        if overlap:
            raise ValueError(f"{path}: shared camera sites across splits: {', '.join(sorted(overlap))}.")
        clips = {}
        if "holdout" in manifests:
            _, payload = manifests["holdout"]
            clips = {row["id"]: row for row in payload["sessions"]}
            if len(clips) != len(payload["sessions"]):
                raise ValueError(f"{path}: duplicate clip IDs in holdout manifest.")
        return cls(path, report, manifests, clips)

    @property
    def complete(self):
        return self.report.get("run_mode") == "benchmark" and self.report.get("status") == "complete"

    def rows(self):
        """Use complete original clips once per schedule. Paired derivatives stay separate."""
        if not self.complete:
            return []
        rows, seen = [], set()
        for row in self.report["trials"]:
            if (row.get("status") != "ok" or row.get("replay_frame_limit") is not None
                    or row.get("lighting_mode") not in {"day", "ir"}):
                continue
            clip_id = row["clip_id"]
            ref = self.clips.get(clip_id)
            if self.clips and (ref is None or ref["camera_site_id"].casefold() != row["camera_site_id"].casefold()):
                raise ValueError(f"{self.path}: trial {clip_id} does not match its manifest site.")
            if row.get("source_clip_id") or (ref and ref.get("source_clip_id")):
                continue
            expected = row.get("expected_frame_count")
            if expected is not None and row.get("decoded_frames") != expected:
                continue
            key = (row["schedule"], row.get("sha256") or clip_id)
            if key in seen:
                raise ValueError(f"{self.path}: repeated trial for {clip_id} and {row['schedule']}.")
            seen.add(key)
            rows.append(row)
        return rows

    def negative_exposure(self, row):
        """Return negative seconds and alarms only when both can be established."""
        seconds, alerts = row.get("camera_seconds"), row.get("exit_alert_count")
        if not (number(seconds) and seconds > 0 and count(alerts)):
            return None
        observed_seconds, observed_alerts = row.get("negative_camera_seconds"), row.get("negative_alerts")
        if number(observed_seconds) and 0 < observed_seconds <= seconds and count(observed_alerts):
            if observed_alerts <= alerts:
                return observed_seconds, observed_alerts
            raise ValueError(f"{self.path}: negative alarm count exceeds the clip alarm count.")

        ref = self.clips.get(row["clip_id"])
        if not ref:
            return None
        annotation = ref
        if ref.get("annotation"):
            manifest = self.manifests["holdout"][0]
            dataset = manifest.parent.parent.resolve()
            path = (dataset / ref["annotation"]).resolve()
            if (not path.is_relative_to(dataset) or not path.is_file()
                    or sha256(path) != row.get("annotation_sha256")):
                return None
            annotation = read_object(path)
        events = annotation.get("events", [])
        if events and all(event.get("is_negative_only") is True for event in events):
            return seconds, alerts
        intervals = ref.get("empty_intervals_seconds", annotation.get("empty_intervals_seconds", []))
        if alerts != 0 or not intervals:
            return None
        # A zero-alert complete clip also had zero alerts in each verified empty interval.
        previous, exposure = 0, 0
        for start, stop in sorted(intervals):
            if not all(number(v) for v in (start, stop)) or not previous <= start < stop <= seconds:
                raise ValueError(f"{self.path}: invalid verified empty intervals for {row['clip_id']}.")
            exposure += stop - start
            previous = stop
        return exposure, 0


def operating_point(evidence, rows):
    if not rows:
        return None
    scored = [row for row in rows if isinstance(row.get("accuracy"), dict)
              and number(row.get("camera_seconds")) and row["camera_seconds"] > 0
              and all(count(row["accuracy"].get(key)) for key in
                      ("matched_exits", "missed_exits", "false_alerts"))]
    negatives = [entry for row in rows if (entry := evidence.negative_exposure(row)) is not None]
    seconds = sum(row["camera_seconds"] for row in scored)
    matched = sum(row["accuracy"]["matched_exits"] for row in scored)
    missed = sum(row["accuracy"]["missed_exits"] for row in scored)
    false = sum(row["accuracy"]["false_alerts"] for row in scored)
    negative_seconds = sum(item[0] for item in negatives)
    negative_alerts = sum(item[1] for item in negatives)
    return {
        "clips": len(rows), "scored": len(scored),
        "scans": sum(row["aux_scans_used"] for row in rows) if all(count(row.get("aux_scans_used")) for row in rows) else None,
        "matched": matched if scored else None, "labeled": matched + missed if scored else None,
        "recall": matched / (matched + missed) if matched + missed else None,
        "scored_hours": seconds / HOUR if scored else None,
        "false": false if scored else None, "false_rate": false * HOUR / seconds if seconds else None,
        "negative_hours": negative_seconds / HOUR if negatives else None,
        "negative_alerts": negative_alerts if negatives else None,
        "upper": negative_report(negative_seconds, negative_alerts)["negative_alerts_95pct_upper_per_camera_hour"],
    }


def tracker_points(report):
    trackers, caches = {}, {}
    for model in report.get("models", {}).values():
        tracker = model.get("tracker")
        if tracker not in ("current", "iou_only", "bytetrack"):
            continue
        sessions = model.get("sessions", [])
        if not sessions or any(not row.get("session") or not row.get("detection_cache") for row in sessions):
            continue
        keys = {row["session"]: row["detection_cache"] for row in sessions}
        if len(keys) != len(sessions) or tracker in trackers:
            raise ValueError(f"Duplicate tracker model or replay sessions for {tracker}.")
        if caches and caches != keys:
            raise ValueError("Tracker ablations must share identical sessions and detection caches.")
        caches = keys
        metrics = model.get("metrics", {})
        matched, missed = metrics.get("matched_exits"), metrics.get("missed_exits")
        labeled = matched + missed if count(matched) and count(missed) else None
        trackers[tracker] = {
            "switches": metrics.get("fence_id_switches"), "matched": matched, "labeled": labeled,
            "recall": matched / labeled if labeled else None,
        }
    return trackers, caches


def hardware_point(rows):
    if not rows:
        return None
    timed = [row for row in rows if number(row.get("process_cpu_seconds"))
             and number(row.get("replay_wall_seconds")) and row["replay_wall_seconds"] > 0]
    wall = sum(row["replay_wall_seconds"] for row in timed)
    drop = [row for row in rows if count(row.get("dropped_frames")) and count(row.get("selected_frames"))
            and row["dropped_frames"] <= row["selected_frames"]]
    selected = sum(row["selected_frames"] for row in drop)
    result = [
        100 * sum(row["process_cpu_seconds"] for row in timed) / wall if wall else None,
        max((row["peak_process_cpu_pct"] for row in rows if number(row.get("peak_process_cpu_pct"))), default=None),
        max((row["peak_rss_mb"] for row in rows if number(row.get("peak_rss_mb"))), default=None),
        100 * sum(row["dropped_frames"] for row in drop) / selected if selected else None,
    ]
    for key in ("normal_speed_replay_latency", "simulated_live_capture_delay"):
        histogram = Counter()
        for row in rows:
            histogram.update({int(bucket): total for bucket, total in row.get("latency_histograms_ms", {}).get(key, {}).items()})
        result.extend(percentile_ms(histogram, p) for p in (0.5, 0.95))
    return result
