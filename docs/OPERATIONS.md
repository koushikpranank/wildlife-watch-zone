# CPU operation and optional features

Use the standard dashboard installation for one interactive feed, or install
[the headless requirements](../requirements-edge.txt) for terminal-only ONNX operation.

## Boundary arming

Strict mode is the default. It requires two qualified positions inside and two
outside the boundary margin. Under **Fence options → Exit confirmation**, or
with the settings below, adaptive mode also accepts a late crossing when the
same track has high-confidence detections on both sides.

```yaml
live:
  boundary_arming: adaptive
  boundary_early_confidence: 0.70
  boundary_approach_margin: 0.15
```

One observed position near the inside edge can qualify with two progressively
farther outside positions. Two credible positions near the inside edge can
qualify with one clearly outside observation when the boxes overlap and the
track moved well beyond the normal margin. The distance settings are fractions
of the shorter image side. A disappeared animal, an outside-only track, and
small jitter at the edge provide insufficient evidence. The optional night
review model remains a separate visual aid.

## Person fence alerts

Select **People** under **Track inside the fence**. In **Fence options → Person
position**, choose **Body center** for close-up views or **Feet** when the
ground is visible. Two qualifying inside observations confirm a person. An
exit requires a tracked crossing. The dashboard adds both person alert types
when People is selected.

For a headless camera, edit the `live` section in a copy of the full
[`config.yaml`](../config.yaml). This example uses a central rectangle.

```yaml
live:
  boundary_mode: polygon
  boundary_points: [[0.2, 0.25], [0.8, 0.25], [0.8, 0.8], [0.2, 0.8]]
  boundary_groups: [human]
  person_boundary_anchor: center
  alert_statuses: ["PERSON IN FENCE", "PERSON EXIT", "CAMERA OFFLINE", "DEGRADED VIEW"]
```

```bash
python scripts/run_live.py --webcam 0 --config camera.yaml --profile "Low power"
```

The person events use the same local CSV and JPEG evidence as animal exits.
Include `livestock` or `wild_animal` and the `ANIMAL EXIT` status if the same
feed should also log animal exits.

## Detail scans and custom model profiles

**Detail layout** offers the original single area or two tiles, an overlapping
grid, and a wide scan interleaved with overlapping tiles. Use a detail area
where small animals are expected. The full-frame pass still runs first. At
most one eligible extra window runs on a sample, subject to the existing
rate cap and frame-time budget.

```yaml
live:
  detail_zone: {left: 0.15, top: 0.40, right: 0.85, bottom: 0.80}
  crop_mode: fixed
  detail_scan: multiscale
  detail_grid: [2, 3]             # rows, columns, 1 to 4 each
  detail_overlap: 0.25
  detail_crop_sizes: [384, 512]   # wide pass, grid tile
  max_crop_fps: 1.5
```

Choose **Detector model → COCO** for the original labels, or add installed
weights and their exact output labels under `model_profiles` in the configuration.
Use a compatible `.pt` detector or dynamic YOLO `.onnx` export. A class map
assigns model outputs to app groups. The checkpoint must be trained to predict
each new class first.

```yaml
model_profiles:
  ranch-deer:
    weights: models/ranch-deer.onnx
    class_map:
      livestock: ["cow", "calf", "sheep"]
      wild_animal: ["deer"]
```

In the dashboard, select **ranch-deer** after copying the checkpoint into the
repository's `models` directory. Set top-level `model_profile: ranch-deer` to
make it the configured choice. The single-feed CLI also accepts
`--model-profile ranch-deer`. This example requires your own trained model
file. [Training guide](../README.md#fine-tune-on-your-own-footage)

## Concurrent headless feeds

Set `WATCH_ZONE_WEIGHTS` to the ONNX file if you are using the headless installation.
For RTSP sources, set the URL in the named environment variable. Put file paths
and per-feed config paths relative to the feed list.

```yaml
feeds:
  - name: north-gate
    rtsp_env: WATCH_NORTH_RTSP
    profile: Low power
  - name: yard
    webcam: 0
    profile: Low power
    config: yard-watch.yaml
```

```bash
python scripts/run_feeds.py feeds.yaml --output outputs/feeds --interval 2
```

The runner accepts one of `rtsp_env`, `webcam`, or `replay` per feed, plus an
optional `config` or `model_profile`. It starts a separate process for each feed.
Each feed directory has its own `telemetry.csv`, `summary.json`, and
`live/<session>/alerts.csv` with evidence. Use `--seconds` for a time-limited
run or Ctrl+C for graceful shutdown. A failing worker leaves the other feeds
running. Benchmark concurrency on the target machine before adding cameras.

## Sustained-load tests

```bash
python scripts/soak_test.py --empty confirmed-empty.mp4 --mixed crossings.mp4 --minutes 30 --output outputs/soak
```

Repeat `--empty` and `--mixed` for additional clips. The player loops them at
normal speed while keeping the model loaded. Use a per-camera `--config` if
you want boundary exits enabled during the test. Record 15–60 minutes on the
target Windows x64 PC, Raspberry Pi 4/5, or compatible CCTV server.

The report includes average process CPU (100% equals one logical core), sampled
peak RSS, decoded frames left unanalyzed, and the number of frames rejected
after selection. The unanalyzed percentage includes intentional sampling.
Selected-frame discards and the observed analysis rate are reported separately.
Empty footage exposure and its detection alerts determine false alarms per
camera-hour. Mixed alerts are counted separately until matched to labeled
events. Offline and degraded-view notices are excluded from the detection
false-alarm rate. [Labeled crossing benchmark](CROSSING_STUDY.md)

## Optional external alerts

Local CSV and JPEG evidence is the default. Enable one destination in a
trusted local configuration to also deliver alert metadata as JSON.

```yaml
alert_hook:
  enabled: true
  statuses: ["ANIMAL EXIT", "WILDLIFE", "WILDLIFE + PERSON"]
  url_env: WATCH_ZONE_WEBHOOK_URL
  timeout_seconds: 3
  queue_size: 16
```

Use an HTTP(S) endpoint you control. For a process hook, replace `url_env`
with an argument list such as `command: ["python", "handle_alert.py"]`. The
command receives one JSON event on standard input and runs without a shell.
The hook sends metadata, including the local evidence path. JPEG bytes stay
local. Delivery runs separately from capture and detection. A full queue
drops external deliveries, and a failure leaves local evidence available.
The benchmark and soak commands disable external delivery.
