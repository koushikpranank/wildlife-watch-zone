# Live pipeline and requirement map

The analysis worker runs locally. The dashboard displays its current state and
the most recent evidence. The terminal entry point runs the same worker without
a browser. The operating scope is one active feed per dashboard process.

```mermaid
flowchart LR
    A["Webcam, RTSP, or paced file"] --> B["Capture thread"]
    B --> C["Newest-frame buffer"]
    C --> D["CPU detector and optional zone crop"]
    D --> E["Shared watch-zone rules and confirmation"]
    E --> F["Annotated preview"]
    E --> G["Local alert CSV and JPEG evidence"]
    F --> H["Streamlit Live tab"]
    G --> H
```

| Requirement | Implementation | Verification or remaining evidence |
|---|---|---|
| Local webcam and compatible CCTV input | [Video sources and capture](../src/live_capture.py) select an OS webcam index or an RTSP URL provided by the operator. FFmpeg-backed RTSP explicitly uses software decoding and bounded open/read timeouts. | Verified H.264 RTSP using a localhost MediaMTX fixture. Webcam and physical CCTV still need checks on the target equipment. |
| Real-time feed lifecycle | [Capture](../src/live_capture.py) keeps one newest frame. [Live worker](../src/live.py) samples at a configured rate, reconnects after a disconnect, clears stale previews' decision state, and provides temporary replay at source pace. | Unit tests cover capture recovery and replay pacing. The localhost RTSP test also verified offline alert, wildlife alert, publisher disconnection, and resumed analysis after reconnect. |
| Configurable local alerts | [Live controls](../app/live_panel.py) choose alert classes, watch zone, and confidence. [Event logic](../src/pipeline.py) reuses the photo/video rules. [Live worker](../src/live.py) uses status transitions and cooldown to group alerts and records UTC timestamp, frame receipt, model, and JPEG evidence. | Automated replay verifies one wildlife event and saved evidence. No external notification service is needed. |
| CPU and budgeted detail | [Live detector](../src/live_detector.py) measures full-frame inference cost, limits extra passes, and supports off, fixed, and adaptive crops. Boxes from crops are projected back to source coordinates and merged. | Tests cover geometry and rate limiting. [Replay profiling code](../scripts/profile_cpu_replay.py) measures recorded input. Continuous low-end CPU performance still requires a hardware benchmark. |
| Dim or low-quality input | [Live detector](../src/live_detector.py) estimates local brightness and contrast. Three degraded samples raise a review flag. Dark but usable crops may receive another pass. | These simple checks are heuristics. Real dim RGB and IR footage is needed for performance validation. |
| Research-grade fine-tuning | [Detector adapter](../src/detector.py) accepts local weights and the configured label mapping. [Pilot data prep](../scripts/prepare_research_pilot.py) and [evaluation](../scripts/evaluate_research_pilot.py) are repeatable. | The earlier public pilot did not beat the baseline. Use target-camera labels and locked splits before selecting custom weights. |
| Research and IEEE evaluation | [Research plan](../LIVE_VIDEO_RESEARCH_PLAN.md) defines baselines, night event matching, success targets, data requirements, and limitations. | The current software is the prototype for the study. On-site alert latency, nighttime recall, and false-alert rates need independent measurement. |

## Source and output conventions

- `config.yaml` defines model weights, live CPU rate and size, stream timeouts,
  zone bounds, and alerts. Source entry is through the Live tab or CLI.
- `src/live_capture.py` owns the source and emits timestamps and capture status.
  `src/live.py` owns analysis and local alert files. `app/live_panel.py` displays
  the worker state without processing frames in Streamlit reruns.
- JSON and logs report playback time for recordings. For live sources the start
  of the measured delay is when the local receiver reads the frame. This timing
  excludes camera exposure and upstream network transit.
- An alert means confirmed presence inside the marked rectangle. It is not an
  individual crossing or count. Bounding-box bottom centers determine zone
  membership. The proposed tracking experiment is documented separately.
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
