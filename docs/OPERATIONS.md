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

### Bear and deer coverage for a wildlife fence

Keep **Detector model → COCO**. The optional fence supplement runs an
installed bear/deer ONNX model alongside COCO. It checks every other analyzed
frame while idle and follows a credible animal near the fence on consecutive
samples. COCO overlaps with livestock and other conflicting detections can
reject specialist boxes. The same observed entry and exit rules apply.
Specialist boxes support fence tracking. Watch-zone presence alerts and
detail crops use the primary detector.

Add these settings to the existing `live:` section. Draw a fence and include
**Wildlife** in the dashboard's tracking groups. For CLI use, configure
the fence and add `ANIMAL EXIT` to `live.alert_statuses`.

```yaml
  specialist_weights: models/bear-deer.onnx
  specialist_policy: fence
  specialist_size: 640
```

The supplement loads only for a configured wildlife fence. The tested
checkpoint is the expanded export in the [night model pilot](NIGHT_MODEL_PILOT.md).

For a small monochrome night feed, optionally set `live.ir_fence_weights`
to a dynamic ONNX MegaDetector Compact export. Replay checks the first
frame of each source. If its longest side is at most 640 px and the sampled
colors are nearly gray, the worker uses this 352 px detector as its only
supplement. A small filter smooths compression noise. The fence alert
identifies an **animal** and provides entry and exit images. COCO continues
to run at the usual rate and supplies the livestock overlap check.

Enable this option per camera after reviewing its night footage, including
livestock. The compact detector predicts generic animals. Its boxes are
eligible for fence tracking only. [Night and cattle replay report](COMPRESSED_IR_REPLAY.md)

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

The Low power preset requests one FFmpeg decoder thread for local replay and
two for RTSP. Headless runs skip dashboard previews and still save alert
photos, decision traces, and CSV records.
Headless file replay also reuses two capture buffers and gives the analyzer
an independent copy of each selected frame.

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

### Engineering audit controls

The stock COCO profile classifies cow, sheep and horse as livestock. Dog and
cat remain detector labels outside the default livestock group. Custom model
maps still define their own classes.

The settings below are optional. Confirmed exits use the current rule by default.

| Setting | Use |
| --- | --- |
| `live.boundary_short_exit` | Compare one strong, visible outside observation against the standard rule. Requires a previously armed same-ID track. |
| `live.boundary_possible_exit` | Records a possible exit in the timeline if a track disappears near the fence on an outward path. This is a review hint and is excluded from confirmed alerts and exit scores. |
| `live.boundary_anchor_alpha` | Use 1.0 for the original position, or a value from 0.5 to 1.0 to smooth the anchor. Smoothing can add delay. |
| `logging.live_trace_limit_bytes` | Cap the JSON Lines timeline per live session. The dashboard reports when writes pause. Alert CSV and evidence images have separate storage. |
| `camera_profiles.rtsp_sources` | Map a friendly stream name to a server environment variable. Saving a profile stores the friendly name, not the RTSP URL. |
| `run_feeds.py --max-feeds` | Refuse to start a configuration above the operator's measured capacity. An omitted limit preserves existing CLI behavior. |

Review output growth with `python scripts/review_storage.py outputs/watch-zone`.
This command reports the bytes used by application run folders and does not
delete files. The timeline cap helps bound one busy session. Retention for
saved videos and event evidence needs a policy that protects operator exports
and active downloads.

Headless timing reports separate captured frames between selections, expired
selections, long gaps within a capture generation, peak detection work, and
additional inference passes. Capture intervals are measured from frame receipt.
A dropped packet before the camera backend returns a frame is outside these
counters.
