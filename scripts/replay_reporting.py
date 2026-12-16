"""Shared reporting for replay timing and verified negative exposure."""

from math import ceil, isfinite, log
from statistics import median


def delay_percentiles(delays):
    delays = sorted(delays)
    return {
        "latency_median_ms": round(median(delays), 3) if delays else None,
        "latency_p95_ms": round(delays[ceil(0.95 * len(delays)) - 1], 3) if delays else None,
    }


def negative_report(seconds, alerts):
    """Compute rates from unrounded exposure, with no estimate at zero exposure."""
    hours = seconds / 3600
    return {
        "negative_camera_seconds": seconds,
        "negative_camera_hours": hours,
        "negative_alerts": alerts if hours else None,
        "negative_alerts_per_camera_hour": alerts / hours if hours else None,
        "negative_alerts_95pct_upper_per_camera_hour": -log(0.05) / hours if hours and alerts == 0 else None,
    }


def combine_negative_reports(rows):
    return negative_report(sum(row.get("negative_camera_seconds") or 0 for row in rows),
                           sum(row.get("negative_alerts") or 0 for row in rows))


def score_negative(reference, alerts):
    """Use half-open labeled empty intervals, or the entire verified negative-only clip."""
    duration = reference["duration_s"]
    events = reference.get("events", ())
    intervals = reference.get("empty_intervals_seconds", ())
    name = reference.get("id", "Recording")
    if not isinstance(intervals, (list, tuple)):
        raise ValueError(f"{name}: empty intervals must be pairs of source timestamps.")
    previous, seconds = 0, 0
    for interval in intervals:
        if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                or not all(type(value) in (int, float) and isfinite(value) for value in interval)):
            raise ValueError(f"{name}: empty intervals must be pairs of source timestamps.")
        start, stop = interval
        if not previous <= start < stop <= duration:
            raise ValueError(f"{name}: invalid or overlapping empty intervals.")
        if any(start <= event["first_outside_s"] < stop for event in events):
            raise ValueError(f"{name}: labeled exit inside an empty interval.")
        previous, seconds = stop, seconds + (stop - start)
    if reference.get("is_negative_only") is True:
        if events:
            raise ValueError(f"{name}: negative-only recording has labeled exits.")
        intervals, seconds = ((0, duration),), duration
    count = sum(any(start <= row["source_seconds"] < stop for start, stop in intervals) for row in alerts)
    return negative_report(seconds, count)
