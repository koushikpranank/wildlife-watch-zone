# Explainable surveillance

Wildlife Watch Zone shows which detections contributed to an alert, how the app confirmed the event, and what evidence it saved. The React dashboard runs locally on the camera host. The command-line tools, Streamlit monitor, and headless workers use the same detection and tracking code.

## Start the React dashboard

Build the frontend with Node.js 22. On the camera host, use a dynamic YOLOv8 or YOLO11 detection export with raw boxes. If you already have compatible weights, reuse them. Otherwise, export once in the full development environment. [Model export and validation](OPERATIONS.md)

```bash
yolo export model=yolov8n.pt format=onnx dynamic=True imgsz=416 nms=False
```

The ONNX dashboard environment runs without PyTorch. From the repository root on macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
npm ci --prefix frontend
npm run build --prefix frontend
export WATCH_ZONE_WEIGHTS="/absolute/path/to/yolov8n.onnx"
python -m uvicorn app.dashboard_api:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, use the corresponding activation and model path commands below. Run the same install, build, and server commands.

```powershell
.\.venv\Scripts\Activate.ps1
$env:WATCH_ZONE_WEIGHTS = "C:\models\yolov8n.onnx"
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use one server process. This is a single-operator local dashboard. Browser uploads are limited to 150 MiB and the server runs one analysis job or feed at a time. Use the existing headless runner for concurrent feeds. Result files stay under the configured output directory. Keep that folder private if it contains camera footage or people. [Headless setup](OPERATIONS.md)

## Follow a decision

| View | Steps | Evidence |
| --- | --- | --- |
| **Photo review** | Upload an image. Enable overlapping tiles for small subjects, or request the optional detector sensitivity test. | Annotated photo, per-box scores and zone rules, and a downloadable JSON trace. |
| **Recording review** | Upload a recording. Load a frame and draw the virtual fence or enter coordinates. Choose the sampling rate and analyze. Select a crossing or pause and inspect the displayed video time. | Annotated sampled video, wildlife intervals, fence events, CSV activity, and a JSON Lines decision timeline. |
| **Live monitor** | Choose the host webcam, an authorized RTSP address, or a paced replay. Load a reference frame to set the fence. Start the feed and select a recent alert. | Preview, process CPU and RAM, event JPEG, exact alert rule, and its downloadable trace. |

```mermaid
flowchart LR
    A["Photo decode"] --> D["Full-frame detector"]
    B["Recording decode and sampled frames"] --> D
    C["Live capture and newest-frame buffer"] --> D
    D --> E["Optional overlapping crops or live night review"]
    E --> F["Boxes mapped to source coordinates"]
    F --> G["Zone vote and optional fence tracking"]
    G --> H["Annotated media, alerts, and decision records"]
    F --> I["Optional photo masking test"]
```

The trace records the raw model label, score, source-pixel box, watch-zone position, and whether the box supported the zone rule. It shows how many recent samples voted for each group and whether that group appeared in the current sample. Fence events identify the track, anchor point, signed distance to the boundary, and the strict or adaptive rule that led to the event. The visibility record includes brightness, contrast, and a downsampled edge-detail measure. Low contrast and low brightness can both reset fence tracking. Edge detail also depends on scene texture.

The photo sensitivity test masks nine cells individually within the highest-scoring eligible animal box. It reruns the same full-frame or crop pass, then looks for the original label at a box overlap of at least 0.30. The result shows score changes and cells where the model stopped returning a matching box. Scores are model outputs, and the overlay measures sensitivity to artificial masking. A completely missed animal needs a human reference box before it can be investigated. The optional night detector provides possible-animal markers in the live view, with its own eligibility and time-budget record.

## Adjust detail and CPU use

- **Live:** Start with **Low power** on older hardware. It analyzes up to three samples per second and caps the preview refresh separately. Enable the detail option to rotate through overlapping crops when the worker's time and rate budget allow. The latest preview and the latest processed decision may refer to different samples.
- **Offline:** Standard uses the overview. Detail adds a two-by-three grid with 25% overlap and 512 px tile inputs by default. Adjust `offline.detail_zone`, `detail_grid`, `detail_overlap`, and `crop_size` in [config.yaml](../config.yaml). Offline video writes each sample directly to disk. The dashboard keeps the last 300 entries of each event list for display. Full sample evidence remains in the JSON Lines export.
- **Camera quality:** Place both sides of the boundary in view. Use a short empty-scene run and a controlled walk-through with the intended camera. Repeat at night. Camera or compression settings that erase an animal's outline can leave too little detail for a reliable box or track.

Examples using the same pipeline from the command line:

```bash
python scripts/run_image.py photo.jpg --detail --probe --out outputs/photo-review
python scripts/run_video.py recording.mp4 --sample-fps 5 --detail --out outputs/recording-review
python scripts/evaluate_detail.py cattle.webm docs/examples/marked-detail/cattle-reference.json \
  --weights yolov8n.onnx --size 640 --output outputs/detail-audit.json
```

For fence events in the recording CLI, set `live.boundary_mode: polygon` and `live.boundary_points` in a config file and pass `--config`. Video timestamps use the decoder's reported frame rate and sampled frame index. Use constant-frame-rate test copies for precise comparisons across variable-frame-rate inputs.

## Validation

Tests used an Apple Silicon Mac with 24 GiB RAM, OpenCV 5.1.0, ONNX Runtime 1.32.0, and the existing YOLOv8n ONNX weights. The three cattle frames have 39 manually labeled boxes. A match requires the cow label, score of at least 0.60, and box overlap of at least 0.50. [Cattle video and labels](MARKED_DETAIL_REPORT.md#supplied-cattle-video)

| Offline cattle setup | 3.0 s | 9.5 s | 15.5 s | Total |
| --- | ---: | ---: | ---: | ---: |
| 640 px overview | 9/11 | 6/13 | 9/15 | **24/39** |
| Overview plus six overlapping tiles across the frame | 10/11 | 11/13 | 13/15 | **34/39** |
| Overview plus six tiles within the lower strip | 9/11 | 9/13 | 10/15 | **28/39** |

The full 19.17-second cattle file produced 96 analyzed samples at 5 samples/s. The standard offline run took 27.21 s wall clock, averaged 186.4% of one logical core, and peaked at 380 MiB RSS. The six-tile run took 36.42 s, averaged 182.8%, and peaked at 387 MiB. Both timings include decoding, analysis, annotation, encoding, and logging. The lower average CPU percentage in the tiled run still represents more total CPU time. Use the live profile for paced monitoring.

- **React and recording output.** Chrome loaded the cattle photo, showed the nine-cell sensitivity overlay, played the annotated zebra recording, and opened the explanation for both recorded exits at 4.80 s. The paced live replay saved both zebra exit alerts with JPEG and JSON evidence. The layout also fit a 390 px viewport.
- **RTSP.** A loopback publisher sent the daylight zebra clip, stopped, then sent compressed infrared footage. The worker recorded a daylight alert and a camera outage, then resumed analysis on the infrared stream.
- **Infrared and distance.** On this runtime, strict and adaptive replay each matched 3/5 exits in 132.96 s with zero unmatched alarms. At 3.68 s the Andean bear scored 0.653, below the adaptive gate of 0.70. The pre-change build also missed the bear on this runtime. The earlier runtime reached 4/5 in adaptive mode. The distant roe deer remained missed. The separate compressed Andean bear recording produced 45 analyzed samples and no confirmed wildlife status with the primary detector. [Crossing benchmark](CROSSING_STUDY.md) · [Infrared sources and preparation](NIGHT_AND_CCTV_VALIDATION.md)

Treat these as prototype results from known recordings. Field false-alarm rates and sustained performance on older Windows PCs, Raspberry Pi, and deployment CCTV still require longer tests on the intended equipment.
