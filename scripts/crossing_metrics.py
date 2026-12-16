"""Match hand-labeled trajectories and score identity-aware crossing alerts."""

from bisect import bisect_right
from collections import Counter
from statistics import median

import cv2

from scripts.replay_reporting import combine_negative_reports, delay_percentiles, score_negative
from src.boundary import Boundary
from src.live_detector import overlap


def _box_at(timeline, seconds, max_gap):
    index = bisect_right(timeline, seconds, key=lambda sample: sample[0]) - 1
    if index < 0:
        return None
    t0, box0 = timeline[index]
    if seconds == t0:
        return box0
    if box0 is None or index + 1 == len(timeline):
        return None
    t1, box1 = timeline[index + 1]
    if box1 is None or t1 - t0 > max_gap:
        return None
    fraction = (seconds - t0) / (t1 - t0)
    return tuple(a + (b - a) * fraction for a, b in zip(box0, box1))


def _match_frame(references, predictions):
    proposals = sorted((-iou, reference, prediction["track_id"])
                       for reference, truth in references.items() for prediction in predictions
                       if (iou := overlap(truth, prediction["box"])) >= 0.5)
    matched, used = {}, set()
    for _, reference, track_id in proposals:
        if reference not in matched and track_id not in used:
            matched[reference] = track_id
            used.add(track_id)
    return matched


def matched_exit_delays_ms(alarms):
    return [(alarm["source_seconds"] - alarm["first_outside_s"]) * 1000
            for alarm in alarms if alarm.get("outcome") == "matched"]


def latency_metrics(alarms):
    return delay_percentiles(matched_exit_delays_ms(alarms))


def score_session(reference, trace, alerts, *, max_delay=3.0, fence_buffer=None):
    """Score one full session. Ignore track samples between distant/hidden keyframes."""
    events = sorted(reference["events"], key=lambda row: row["first_outside_s"])
    alarms = sorted((row for row in alerts if row["status"] == "ANIMAL EXIT"),
                    key=lambda row: row["source_seconds"])
    negative = score_negative(reference, alarms)
    alarm_times = {row["source_seconds"] for row in alarms}
    alarm_ids = {}
    timelines = {track["id"]: track["keyframes"] for track in reference["tracks"]}
    tracks = {track["id"]: track for track in reference["tracks"]}
    observations = {identity: [] for identity in tracks}
    previous, matches, labeled, switches = {}, 0, 0, 0
    fence_switches = []
    boundary = Boundary(reference["boundary"]) if fence_buffer is not None else None
    contours = {}
    for sample in trace:
        time = sample["seconds"]
        visible = {identity: box for identity, timeline in timelines.items()
                   if (box := _box_at(timeline, time, reference.get("max_gap_seconds", 1.5))) is not None}
        assignment = _match_frame(visible, sample["tracks"])
        for identity, box in visible.items():
            has_box = any(overlap(box, row["box"]) >= 0.5 for row in sample.get("boxes", sample["tracks"]))
            observations[identity].append((time, has_box, assignment.get(identity)))
        if time in alarm_times:
            alarm_ids[time] = {track_id: identity for identity, track_id in assignment.items()}
        for identity, track_id in assignment.items():
            if identity in previous and previous[identity] != track_id:
                switches += 1
                if boundary is not None:
                    width, height = sample["frame_size"]
                    shape = width, height
                    if shape not in contours:
                        contours[shape] = boundary.contour(width, height)
                    box = visible[identity]
                    anchor = ((box[0] + box[2]) * width / 2, box[3] * height)
                    distance = cv2.pointPolygonTest(contours[shape], anchor, True)
                    if abs(distance) <= fence_buffer * min(shape):
                        fence_switches.append({
                            "seconds": time, "reference_id": identity,
                            "previous_track_id": previous[identity], "track_id": track_id,
                            "signed_distance_px": distance,
                        })
            previous[identity] = track_id
        matches += len(assignment)
        labeled += len(visible)

    used_events, details = set(), []
    for alarm in alarms:
        time = alarm["source_seconds"]
        actor = alarm_ids.get(time, {}).get(alarm["track_id"])
        matching = [i for i, event in enumerate(events) if i not in used_events
                    and event["id"] == actor and 0 <= time - event["first_outside_s"] <= max_delay]
        event_index = matching[0] if matching else None
        if event_index is None:
            details.append({**alarm, "reference_id": actor, "outcome": "unmatched_alarm"})
            continue
        used_events.add(event_index)
        event = events[event_index]
        details.append({**alarm, "reference_id": actor, "outcome": "matched",
                        "first_outside_s": event["first_outside_s"],
                        "delay_s": round(time - event["first_outside_s"], 3)})
    false = len(alarms) - len(used_events)
    review = []
    for i, event in enumerate(events):
        if i in used_events:
            continue
        stop = event["first_outside_s"]
        start = event.get("last_inside_s", stop)
        nearby = [row for row in observations[event["id"]] if start - 1 <= row[0] <= stop + max_delay]
        inside = [row for row in nearby if row[0] <= start]
        outside = [row for row in nearby if row[0] >= stop]
        before_ids = {row[2] for row in inside if row[2] is not None}
        after_ids = {row[2] for row in outside if row[2] is not None}
        if not inside or not outside:
            cause = "insufficient_labeled_samples"
        elif not any(row[1] for row in inside) or not any(row[1] for row in outside):
            cause = "missing_detector_box"
        elif not before_ids.intersection(after_ids):
            cause = "track_lost_or_changed"
        else:
            cause = "fence_rule_or_alert_timing"
        track = tracks[event["id"]]
        review.append({**event, "outcome": "missed_exit", "likely_cause": cause,
                       "animal": track.get("label", "unknown"),
                       "conditions": [*reference.get("conditions", []), *track.get("conditions", []),
                                      *event.get("conditions", [])], "nearby_samples": nearby})
    for alarm in details:
        if alarm["outcome"] != "unmatched_alarm":
            continue
        actor = tracks.get(alarm["reference_id"], {})
        empty = any(start <= alarm["source_seconds"] < stop
                    for start, stop in reference.get("empty_intervals_seconds", []))
        cause = ("detection_in_verified_empty" if empty else
                 "fence_rule_or_alert_timing" if actor else "unmatched_track_needs_review")
        review.append({**alarm, "likely_cause": cause, "animal": actor.get("label", "unknown"),
                       "conditions": [*reference.get("conditions", []), *actor.get("conditions", [])]})
    return {
        "seconds": reference["duration_s"],
        "hand_labeled_exits": len(events),
        "matched_exits": len(used_events),
        "missed_exits": [event for i, event in enumerate(events) if i not in used_events],
        "unmatched_alarms": false,
        "false_alerts": false,
        "false_alarms_per_camera_hour": round(3600 * false / reference["duration_s"], 2),
        "identity_switches": switches,
        **({"fence_id_switches": len(fence_switches), "fence_switch_events": fence_switches}
           if boundary is not None else {}),
        "box_matches": matches,
        "labeled_track_samples": labeled,
        "alarms": details,
        "event_review": review,
        **negative,
        **latency_metrics(details),
    }


def aggregate(sessions):
    seconds = sum(row["seconds"] for row in sessions)
    exits = sum(row["hand_labeled_exits"] for row in sessions)
    matched = sum(row["matched_exits"] for row in sessions)
    unmatched = sum(row["unmatched_alarms"] for row in sessions)
    delays = sorted(alarm["delay_s"] for row in sessions for alarm in row["alarms"] if "delay_s" in alarm)
    return {
        "camera_hours": round(seconds / 3600, 6), "seconds": round(seconds, 3),
        "matched_exits": matched, "missed_exits": exits - matched,
        "exit_recall": round(matched / exits, 4) if exits else None,
        "unmatched_alarms": unmatched, "false_alarms_per_camera_hour": round(3600 * unmatched / seconds, 2),
        "false_alerts": unmatched,
        "identity_switches": sum(row["identity_switches"] for row in sessions),
        **({"fence_id_switches": sum(row["fence_id_switches"] for row in sessions)}
           if sessions and all("fence_id_switches" in row for row in sessions) else {}),
        "matched_track_samples": sum(row["box_matches"] for row in sessions),
        "labeled_track_samples": sum(row["labeled_track_samples"] for row in sessions),
        "median_delay_s": median(delays) if delays else None,
        "delay_range_s": [delays[0], delays[-1]] if delays else None,
        "event_review_counts": dict(Counter(item["likely_cause"] for row in sessions
                                            for item in row.get("event_review", ()))),
        **combine_negative_reports(sessions),
        **latency_metrics(alarm for row in sessions for alarm in row["alarms"]),
    }
