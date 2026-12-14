# Camera setup and crossing review

## Prepare a reference manifest

Follow the [labeling guide](DATA_COLLECTION_AND_LABELING.md) to prepare time-stamped boxes, stable track IDs, crossing times, and verified empty intervals. Keep complete sites separate when splitting training, tuning, and final evaluation. Use the [public study manifest](examples/crossing-study/references.json) as a format example.

## Review errors and compare options

Run from the repository root with Python 3.11 or later, the project dependencies, the labeled media, and an installed ONNX detector.

```powershell
.\.venv\Scripts\python.exe scripts/crossing_review.py docs/examples/crossing-study/references.json outputs/crossing-study/media --weights C:\models\yolov8n.onnx --output outputs/crossing-review
```

On macOS or Linux, substitute `.venv/bin/python` and the local ONNX path.

The comparison runs one configuration at a time on the same recordings. It compares the production motion tracker with full frames, the motion tracker plus budgeted crops around uncertain tracks, and an IoU tracker that associates detections by box overlap. The detector and fence rule are shared. `REVIEW.md` and `event-review.csv` give timestamps, suspected causes, and breakdowns by known conditions and species. The per-run summaries include missed exits, unmatched alarms per hour, ID switches, delay, CPU and peak memory. Decode and track traces provide evidence to check each diagnosis in the source recording.

A crop near an existing track can help maintain it. It depends on the main detector finding the animal first. An unmatched alert can be a false alarm, an incomplete label, or an identity mismatch. Review the timestamp before drawing a conclusion. Compare complete, hand-labeled sites and inspect empty periods before deploying a new tracker or scan policy.

## Save camera settings and review quality

In **Live monitor**, set the source, fence and watch zone, then open **Camera profiles and tuning**. Choose a model from the server configuration, adjust analysis FPS and detector/alert confidence if needed, and save a named profile. The server stores it in `camera-profiles.json` under the configured output directory.

For repeat-use RTSP feeds, list a name and environment variable under `camera_profiles.rtsp_sources` in `config.yaml` and set the URL in the server's environment. Pick the name from **Configured stream**. Manually entered RTSP URLs are excluded from the saved profile. Older browser profiles appear with a **(browser)** label and can be saved to the server.

The Camera preview warns about dark, low contrast, or soft views, and sustained changes from the session's reference image. Movement, focus, and obstruction messages are estimates. Check the physical camera and fence alignment when a warning persists.

## Windows deployment checklist

1. Install the [dashboard dependencies and build the frontend](../README.md#windows-powershell-setup). Use an existing CPU ONNX model to avoid needing PyTorch on the target machine.
2. Verify that Windows allows desktop camera use or that the Windows PC can reach the authorized RTSP stream. Start at **Low power** and confirm the correct feed and fence alignment.
3. Run a one-minute connection diagnostic on the Windows PC. Then repeat for 15–60 minutes on each intended camera and replay the same labeled crossing sessions on that machine.

```powershell
$env:WATCH_ZONE_WEIGHTS = "C:\models\yolov8n.onnx"
.\.venv\Scripts\python.exe scripts/camera_diagnostics.py --webcam 0 --seconds 60 --output outputs/windows-camera-check
```

Use `--rtsp-env WATCH_ZONE_CAMERA` for an RTSP URL held in that environment variable, or `--replay <file>` for a recording. Inspect `diagnostics.json` for host, connection, observed capture/analysis FPS, CPU, peak RAM, read interruptions and frames discarded after selection. `telemetry.csv` provides the time series. Capture sampling deliberately skips most source frames when analysis FPS is lower than capture FPS. The discarded-after-selection rate measures a different failure, where a selected frame could not be used. Camera-side packet losses are outside those counts.
