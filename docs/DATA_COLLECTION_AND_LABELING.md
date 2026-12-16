# Camera footage collection and labeling guide

This project needs complete, fixed-camera recordings to tell whether an animal
was detected, tracked, and correctly reported as crossing a fence. Short clips
or selected stills cannot measure missed exits or false alerts per camera-hour.

## Record these sessions

For each camera site, keep original timestamps and record both sides of the
boundary in one continuous view. Include:

- Daylight color and infrared night footage, with empty periods before and
  after animal visits.
- Livestock-only periods, wildlife, distant or small animals, overlap, brief
  occlusion, motion blur, and two animals crossing together.
- Complete camera sessions, including times when nothing happens. Do not cut
  footage down to only successful detections.
- Camera/site ID, date and time zone, day/night or IR mode, resolution, frame
  rate, and any known camera movement or outage.

Use footage that you own or are allowed to evaluate. Keep the original files
read-only and record a checksum. Label copies after confirming video time and
frame timing.

## Label animals through time

For each animal, assign a stable ID for the whole session. At sampled timestamps,
record its label and box as normalized `x1, y1, x2, y2` values from 0 to 1. Use
`null` when it is hidden or cannot be judged; do not draw an estimated box
through an occlusion. Mark the boundary polygon in the same normalized image
coordinates. For every real exit, record the last clearly inside time and the
first clearly outside time; that interval captures uncertainty between frames.
Keep a note for uncertain species labels instead of guessing.

The existing [crossing manifest](examples/crossing-study/references.json) shows
the checked-in JSON layout. A new session should include the same core fields:

```json
{
  "id": "site-01-night-2027-01-15",
  "site": "site-01",
  "scope": "new_camera_holdout",
  "file": "site-01-night-2027-01-15.mp4",
  "duration_s": 3600,
  "boundary": [[0.2, 0.4], [0.8, 0.4], [0.8, 0.9], [0.2, 0.9]],
  "tracks": [{
    "id": "animal-01",
    "label": "deer",
    "keyframes": [[12.0, [0.4, 0.5, 0.5, 0.8]], [13.0, null], [14.0, [0.5, 0.5, 0.6, 0.8]]]
  }],
  "events": [{"id": "animal-01", "last_inside_s": 14.0, "first_outside_s": 14.4}]
}
```

Add source, permission/license, source hash, frame count, video dimensions, and
the preparation command to the manifest as shown in the existing study.
Set an explicit `camera_site_id` and `lighting_mode` (`day` or `ir`) for
each session. In mixed recordings, record manually verified empty intervals
as `empty_intervals_seconds` with sorted, nonoverlapping `[start, stop)`
bounds. In split manifests, use `is_negative_only: true` for a session
reviewed end to end with no target crossing, such as an empty or livestock-only
control. An empty list of annotated exits alone does not verify negative exposure.

## Keep test sites unseen

Assign whole sites to training, validation, or test before extracting frames.
Never put recordings from the same physical camera or neighboring time periods
in both training and test. Use training sites to fit weights; validation sites
to choose settings; and test sites once for the final comparison. Include at
least several different sites in the held-out test. Keep empty and
livestock-only sessions in every split so false alarms can be measured.

## Compare the pipeline fairly

Compare COCO only, periodic auxiliary scans, and selective rechecking on the
same full sessions, boundary polygons, sampling rate, hardware limits, and
alert rules. Use the same auxiliary model and scan allowance for both
auxiliary policies and report actual executed scans. Report the following:

- Missed exits and exit recall.
- Unmatched exit alerts per scored camera-hour. Report alerts and verified
  negative camera-hours separately. At zero negative alerts and positive
  exposure, report the one-sided 95% Poisson upper bound.
- Identity switches and labeled box matches, separated by day, IR, distant,
  overlapping, and occluded cases.
- Median and 95th-percentile delay from the first clearly outside time to the
  matching alert. Track live transport and frame processing latency separately.
- Analyzed and dropped frames, average CPU per logical core, and peak worker
  memory during short runs and 15–60 minute soaks.

Use the trace to classify each miss as detection, tracking, or fence-rule
failure. Mark insufficient evidence when a gap in visibility, labels, or
analyzed frames prevents attribution. Retain extra passes only if their
held-out exit gains justify their CPU, memory, and delay cost.

## Current data and open requirements

The repository currently has five publicly sourced, hand-labeled clips across
Nairobi, Bulgaria, Peru, and Oregon, totaling 132.96 seconds. This is useful
for regression checks, but it is not enough to establish transfer to new sites
or a dependable false-alarm rate. The current Windows target is described only
as an old Windows PC; its exact CPU, RAM, Windows version, and camera feed are
not available here. Mac replay numbers must not be presented as measurements
from that PC.

When new site recordings and the Windows PC are available, add them as a
separate manifest and result folder. Keep the COCO model active until the
candidate improves the site-held-out crossing metrics and meets the actual
device budget.
