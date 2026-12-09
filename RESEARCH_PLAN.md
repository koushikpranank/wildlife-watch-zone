# Wildlife Watch Zone research and presentation plan

For the next phase, see the [CPU-only live video research plan](LIVE_VIDEO_RESEARCH_PLAN.md),
which covers webcam and CCTV feeds, nighttime conditions, and IEEE readiness.

## Research question and USP

Can **zone-aware video analysis** recover more small, distant wildlife in an
area of interest while keeping false alerts and processing time low? The
proposed USP is **an on-device wildlife reviewer that concentrates detail where
it matters and attaches visual evidence to each event**. The deliverable is a
dashboard and event report for uploaded camera footage.

The working app lets a reviewer mark a virtual rectangle, shows animals inside
and outside it, and groups confirmed wildlife observations into timestamped
intervals. It flags people and wildlife together for review. The study will
measure whether targeted cropping and tracking make those reports more useful.

```mermaid
flowchart LR
    Input["Upload a photo or video"] --> Scan["Detect people and animals"]
    Scan --> Zone["Check the on-screen watch zone"]
    Zone --> Evidence["Group wildlife observations"]
    Evidence --> Review["Review annotated footage and timestamps"]
```

## Experiment design

| Variant | What it measures |
|---|---|
| A. Pretrained YOLOv8n, full frame at 640 px | Current video detection baseline |
| B. Pretrained YOLOv8n, larger full frame | Effect of processing the entire image at higher resolution |
| C. Full frame plus overlapping crops of the watch zone | Effect of concentrating detail inside the marked region |
| D. Fine-tuned detector, same settings as A and C | Effect of training on relevant footage and whether training complements cropping |
| E. Best detector plus tracking across the zone boundary | Whether tracking improves entry and exit times and reduces duplicate alerts |

Pin model versions, score thresholds, sampling rate, and the marked zone in
each run. Set thresholds on validation clips before using held-out clips.
Sliced inference is established prior work. The proposed contribution is a
measured trade-off between zone-specific recall, report accuracy, and local
processing time. [SAHI paper](https://arxiv.org/abs/2202.06934)

## Data and measurements

- Collect recordings from different cameras or sessions. Include empty clips,
  people, livestock, wildlife, overlapping animals, varied lighting, and
  animals on both sides of the virtual boundary. Keep all frames from a
  recording session in the same split.
- Independently label visible objects and their start and end times inside the
  zone. Audit object boxes and have another reviewer check a sample of the
  video events. Keep the previous cattle demo as development material.
- Report per-class precision and recall, recall for small animals, false
  wildlife alerts per hour, missed wildlife intervals, time to first alert,
  and median and 95th-percentile local processing time. Count people and
  wildlife observed together as a separate review case.
- Start with a target of a 10 percentage-point increase in distant-animal
  recall over 640 px full-frame detection, with no increase in false alerts on
  the same held-out clips. Report counts and uncertainty even if the target
  is missed.
- The [public-data pilot](docs/PUBLIC_DATA_PILOT.md) compared pretrained
  and fine-tuned weights using [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)
  and public cattle footage. The 36-photo test favored the pretrained model.
  Use that result to motivate better-matched training and a real zone-event test.

## Build and present

| Milestone | Work | Evidence |
|---|---|---|
| 1. Establish a local review workflow | Mark a watch zone and log where and when wildlife is seen. | Working photo and video demo, annotated media, downloadable activity CSV. |
| 2. Compare detection strategies | Run full frames, higher resolution, and overlapping zone crops. | Accuracy, false positives, and speed on identical held-out clips. |
| 3. Improve temporal reporting | Add object tracking and estimate boundary entry and exit times. | Missed intervals, duplicate alarms, and review timestamps. |
| 4. Publish a reproducible study | Share permitted source manifests, splits, settings, metrics, and limitations. | A pipeline diagram, results chart, error-analysis slide, and three short replays. |

Open with the distant cattle the baseline missed. Then show the watch-zone
overlay, one livestock-only clip, one wildlife interval, and one clip with a
person and wildlife together. Finish with the held-out results and a concrete
failure case. The demo runs against recorded media on the laptop.
