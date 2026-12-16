"""Validate labeled tuning and holdout manifests before benchmarking.

Run: python scripts/validate_dataset_split.py DATASET_DIR

The dataset directory contains manifests/tuning.json and manifests/holdout.json.
Each manifest is a JSON object with a sessions array. Each session supplies
id, file, camera_site_id, source_clip_id, and either inline events or an
annotation path. Paths are relative to DATASET_DIR. An annotation is a JSON object
with an events array and an optional camera_site_id matching the session.

Set source_clip_id to null for an original, or to the original session's id
for a derived clip, including a compressed copy. Source and derived sessions
must share a site and a split. Provenance is checked from these declarations.

An event needs track_id (a nonblank string or nonnegative integer),
lighting_mode (day or ir), is_negative_only (a boolean), crossing_frame
(a nonnegative integer), and crossing_timestamp (nonnegative seconds).
Negative-only records use null for both crossing fields and may use null
for track_id. Both manifests and all annotations are read without changes.
"""

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys


EVENT_FIELDS = ("track_id", "lighting_mode", "is_negative_only",
                "crossing_frame", "crossing_timestamp")


@dataclass(frozen=True)
class Session:
    clip_id: str
    site: str
    split: str
    media: Path
    source: str | None
    location: str


def read_json(path, location):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{location}: cannot read JSON: {error}") from error


def is_identifier(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def dataset_file(root, value, field, location):
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise ValueError(f"{location}: {field} must be a file path relative to the dataset directory.")
    try:
        file = (root / value).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{location}: cannot resolve {field} {value!r}: {error}") from error
    if not file.is_relative_to(root):
        raise ValueError(f"{location}: {field} {value!r} is outside the dataset directory.")
    if not file.is_file():
        raise ValueError(f"{location}: {field} {value!r} is missing or is not a file.")
    return file


def validate_event(event, location):
    if not isinstance(event, dict):
        raise ValueError(f"{location}: expected an event object.")
    missing = [field for field in EVENT_FIELDS if field not in event]
    if missing:
        raise ValueError(f"{location}: missing {', '.join(missing)}.")

    if event["lighting_mode"] not in ("day", "ir"):
        raise ValueError(f"{location}: lighting_mode must be 'day' or 'ir'.")
    negative = event["is_negative_only"]
    if type(negative) is not bool:
        raise ValueError(f"{location}: is_negative_only must be a boolean.")

    track_id = event["track_id"]
    if not ((negative and track_id is None) or is_identifier(track_id)
            or (type(track_id) is int and track_id >= 0)):
        raise ValueError(f"{location}: track_id must identify a track "
                         "(a nonblank string or nonnegative integer).")

    frame, seconds = event["crossing_frame"], event["crossing_timestamp"]
    if negative:
        if frame is not None or seconds is not None:
            raise ValueError(f"{location}: crossing_frame and crossing_timestamp "
                             "must be null when is_negative_only is true.")
        return
    if type(frame) is not int or frame < 0:
        raise ValueError(f"{location}: crossing_frame must be a nonnegative integer.")
    if (type(seconds) not in (int, float) or seconds < 0
            or (type(seconds) is float and not isfinite(seconds))):
        raise ValueError(f"{location}: crossing_timestamp must be a finite, nonnegative time in seconds.")


def validate_annotations(root, record, site, location):
    if ("annotation" in record) == ("events" in record):
        raise ValueError(f"{location}: supply either an annotation path or inline events.")
    if "annotation" in record:
        annotation = dataset_file(root, record["annotation"], "annotation", location)
        location = f"{location}, annotation {record['annotation']!r}"
        record = read_json(annotation, location)
        if not isinstance(record, dict):
            raise ValueError(f"{location}: expected an annotation object with an events array.")
        if "camera_site_id" in record:
            annotation_site = record["camera_site_id"]
            if not is_identifier(annotation_site) or annotation_site.casefold() != site.casefold():
                raise ValueError(f"{location}: annotation camera_site_id {annotation_site!r} "
                                 f"does not match {site!r}.")
    events = record.get("events")
    if not isinstance(events, list):
        raise ValueError(f"{location}: events must be an array.")
    for index, event in enumerate(events):
        validate_event(event, f"{location}, events[{index}]")


def read_manifest(root, split):
    path = root / "manifests" / f"{split}.json"
    data = read_json(path, str(path))
    if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
        raise ValueError(f"{path}: expected a manifest object with a sessions array.")
    for index, record in enumerate(data["sessions"]):
        location = f"{path}: sessions[{index}]"
        if not isinstance(record, dict):
            raise ValueError(f"{location}: expected a session object.")
        clip_id, site = record.get("id"), record.get("camera_site_id")
        location += f" (file={record.get('file')!r}, id={clip_id!r}, camera_site_id={site!r})"
        if not is_identifier(clip_id):
            raise ValueError(f"{location}: id must be a nonblank string without surrounding whitespace.")
        if not is_identifier(site):
            raise ValueError(f"{location}: camera_site_id must be a nonblank string without surrounding whitespace.")
        source = record.get("source_clip_id")
        if "source_clip_id" not in record or (source is not None and not is_identifier(source)):
            raise ValueError(f"{location}: source_clip_id must be explicit: null for an original "
                             "or the id of its original clip.")
        media = dataset_file(root, record.get("file"), "file", location)
        validate_annotations(root, record, site, location)
        yield Session(clip_id, site, split, media, source, location)


def validate_splits(sessions):
    by_id = {}
    by_media = {}
    for session in sessions:
        if session.clip_id in by_id:
            raise ValueError(f"Duplicate clip id {session.clip_id!r}: {session.location}; "
                             f"{by_id[session.clip_id].location}")
        if session.media in by_media:
            raise ValueError(f"Duplicate clip file: {session.location}; {by_media[session.media].location}")
        by_id[session.clip_id] = session
        by_media[session.media] = session

    for session in sessions:
        if session.source is None:
            continue
        source = by_id.get(session.source)
        if source is None:
            raise ValueError(f"{session.location}: source_clip_id {session.source!r} "
                             "is absent from the tuning and holdout manifests.")
        if source.source is not None:
            raise ValueError(f"source_clip_id must refer to an original clip: {session.location}; {source.location}")
        if source.split != session.split or source.site.casefold() != session.site.casefold():
            raise ValueError(f"source_clip_id must share the split and camera_site_id with its derived clip: "
                             f"{session.location}; {source.location}")

    by_site = {}
    for session in sessions:
        other = by_site.setdefault(session.site.casefold(), session)
        if other.split != session.split:
            raise ValueError(f"camera_site_id leakage: {other.location}; {session.location}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="Dataset directory containing both split manifests and media.")
    args = parser.parse_args(argv)
    try:
        root = args.dataset.resolve()
        tuning = list(read_manifest(root, "tuning"))
        holdout = list(read_manifest(root, "holdout"))
        validate_splits(tuning + holdout)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    for split, clips in (("tuning", tuning), ("holdout", holdout)):
        sites = {clip.site.casefold() for clip in clips}
        print(f"{split}: {len(clips)} clip{'s' if len(clips) != 1 else ''}, "
              f"{len(sites)} site{'s' if len(sites) != 1 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
