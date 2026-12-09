# Live pipeline and requirement map

The analysis worker runs locally. The dashboard displays its current state and
the most recent evidence. The terminal entry point runs the same worker without
a browser. The operating scope is one active feed per dashboard process.
For concurrent cameras, the headless runner starts one worker process per feed.
[Headless operation and optional features](OPERATIONS.md)

```mermaid
flowchart LR
    A["Webcam, RTSP, or paced file"] --> B["Capture thread"]
    B --> C["Newest-frame buffer"]
    C --> D["CPU detector and optional zone crop"]
    D --> E["Shared watch-zone rules and confirmation"]
    D --> T["Optional tracker and fence alerts"]
    E --> F["Annotated preview"]
    E --> G["Local alert CSV and JPEG evidence"]
    T --> F
    T --> G
    F --> H["Streamlit Monitor tab"]
    G --> H
```

| Requirement | Implementation | Verification or remaining evidence |
|---|---|---|
| Local webcam and compatible CCTV input | [Video sources and capture](../src/live_capture.py) select an OS webcam index or an RTSP URL provided by the operator. FFmpeg-backed RTSP uses software decoding and bounded open/read timeouts. The webcam can supply a preview before the detector loads. | Verified the built-in Mac webcam and localhost H.264 RTSP. Repeat on the deployment equipment. |
| Real-time feed lifecycle | [Capture](../src/live_capture.py) keeps one newest frame. [Live worker](../src/live.py) samples at a configured rate, reconnects after a disconnect, clears stale previews' decision state, and provides temporary replay at source pace. | Unit tests cover capture recovery and replay pacing. The localhost RTSP test also verified offline alert, wildlife alert, publisher disconnection, and resumed analysis after reconnect. |
| Configurable local alerts | [Live controls](../app/live_panel.py) choose alert classes, watch zone, and confidence. [Event logic](../src/pipeline.py) reuses the photo/video rules. [Live worker](../src/live.py) uses status transitions and cooldown to group alerts and records UTC timestamp, frame receipt, model, and JPEG evidence. | Automated replay verifies one wildlife event and saved evidence. No external notification service is needed. |
| Virtual fence alerts | The [fence editor](../app/fence_editor.py) saves a drawn polygon. [Tracking](../src/animal_tracks.py) confirms a person inside or tracks an exit through observed positions on both sides. | The [crossing study](CROSSING_STUDY.md) reports 3/5 animal exits in strict mode and 4/5 in adaptive mode. A [staged person replay](NIGHT_AND_CCTV_VALIDATION.md#person-fence-test) exercised both person alerts. |
| CPU and budgeted detail | [Live detector](../src/live_detector.py) limits extra passes for the watch zone or a separate marked area. [ONNX inference](../src/onnx_detector.py) supports a lighter CPU installation. | [Marked detail benchmark](MARKED_DETAIL_REPORT.md) compares full-frame and crop accuracy, CPU and RAM on the supplied video. Continuous low-end performance still needs a hardware benchmark. |
| Dim or low-quality input | [Live detector](../src/live_detector.py) estimates local brightness and contrast. Three degraded samples raise a review flag. An optional camera-trap detector can show a possible animal for review. | [Infrared tests](FIELD_BENCHMARK_REPORT.md) show existing limitations, including missed animals and incorrect species labels. |
| Research-grade fine-tuning | [Detector adapter](../src/detector.py) accepts local weights and the configured label mapping. [Pilot data prep](../scripts/prepare_research_pilot.py) and [evaluation](../scripts/evaluate_research_pilot.py) are repeatable. | The earlier public pilot did not beat the baseline. Use target-camera labels and locked splits before selecting custom weights. |
| Research and IEEE evaluation | [Research plan](../LIVE_VIDEO_RESEARCH_PLAN.md) defines baselines, night event matching, success targets, data requirements, and limitations. | The current software is the prototype for the study. On-site alert latency, nighttime recall, and false-alert rates need independent measurement. |

## Source and output conventions

- `config.yaml` defines model weights, live CPU rate and size, stream timeouts,
  zone bounds, and alerts. Source entry is through Monitor or the CLI.
- `src/live_capture.py` owns the source and emits timestamps and capture status.
  `src/live.py` owns analysis and local alert files. `app/live_panel.py` displays
  the worker state without processing frames in Streamlit reruns.
- JSON and logs report playback time for recordings. For live sources the start
  of the measured delay is when the local receiver reads the frame. This timing
  excludes camera exposure and upstream network transit.
- Blue watch-zone alerts use the bottom center of each detection box. The
  mint fence uses that point for animals. For people, it can use either the
  box center or the bottom center. Fence events include a session-local track
  ID and the polygon in the CSV's `exit_boundary` field.
- The fixed and adaptive options use the same per-second cap and estimated
  frame-budget guard. The guard cannot predict all delays. The experiment must
  compare measured CPU cost, deadline recall, and false alerts.

## Useful checks

Run `python -m unittest discover -s tests` for automated checks and use the
CLI's `--replay` command for an end-to-end local media test. Before installing
at a site, repeat the following on the target CPU and camera:

1. Observe a stable live feed in each camera mode. Record resolution, codec,
   analysis rate, and observed frame age.
2. Disconnect and reconnect the source. Verify the offline warning and recovery.
3. Test wildlife, livestock-only footage, a person, and a dark or blocked view.
   Confirm saved evidence and timestamps match the displayed results.
4. Use a labeled held-out set when reporting detection and alert accuracy.
