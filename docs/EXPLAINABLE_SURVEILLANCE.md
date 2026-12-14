# Explainable surveillance

Wildlife Watch Zone shows which detections contributed to an alert, how the app confirmed the event, and what evidence it saved. The React and TypeScript dashboard is served locally by FastAPI. Offline analysis and live monitoring share the same Python detection and tracking code.

## Project flow in plain English

1. **Choose input.** Use a webcam, an authorized CCTV stream, a photo, or a recording.
2. **Mark the area.** The watch zone checks whether animals are present. Draw a separate fence when the goal is to alert on an animal crossing out.
3. **Detect and follow.** The model draws animal boxes. Video tracking tries to keep the same ID as an animal moves. Optional detail scans inspect selected regions at higher resolution.
4. **Apply the rule.** Presence rules check the watch zone. Fence rules check a tracked path and confirm a crossing across sampled frames.
5. **Review the evidence.** The dashboard shows the event image, track ID, timestamp, model boxes, and the rule that produced the alert. Local CSV and JSON traces support later review.

The app's setup checklist follows these steps. A drawn fence is optional for
presence monitoring, but required for track-based fence crossing alerts. When
the checklist says a source is ready, it means its settings are present; the
feed still needs to be started to confirm the camera connection.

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
    subgraph Inputs
        A["Webcam or authorized CCTV"]
        B["Uploaded photo or recording"]
    end
    A --> C["Live capture keeps newest frame"]
    B --> D["Offline media worker"]
    C --> E["Shared image-processing pipeline"]
    D --> E
    E --> F["Resize and check image quality"]
    F --> G["Active COCO model draws boxes and scores"]
    G --> H["Optional detailed crop or night review"]
    H --> I["Map boxes and labels to the source frame"]
    I --> J["Watch-zone presence check"]
    I --> K["Track IDs and fence-crossing check"]
    J --> L["Decision explanation"]
    K --> L
    L --> M["React and TypeScript dashboard"]
    L --> N["Local alert, image, CSV, and JSON trace"]
```

### Software architecture

```mermaid
flowchart TB
    subgraph UI["Operator interface"]
        R["React and Vite dashboard"]
    end
    subgraph Services["Local application services"]
        API["FastAPI: feed controls, uploads, and job status"]
        LIVE["LiveSession: capture, pacing, and reconnect"]
        OFF["Offline worker: photo and recording jobs"]
    end
    subgraph Vision["Shared vision and decision code"]
        DET["CPU detector and optional detail scanner"]
        ZONE["Watch-zone rules and temporal confirmation"]
        TRACK["AnimalTracker and virtual fence rules"]
        TRACE["Explanation and evidence writer"]
    end
    R <--> API
    API --> LIVE
    API --> OFF
    LIVE --> DET
    OFF --> DET
    DET --> ZONE
    DET --> TRACK
    ZONE --> TRACE
    TRACK --> TRACE
    TRACE --> R
    TRACE --> STORE["Local output files"]
```

The React dashboard is the operator interface. FastAPI runs its live and
uploaded-media jobs. The optional alert webhook is disabled by default; local
evidence is the normal output. Every analyzed live sample is appended to the
session's `decisions.jsonl`; the UI shows recent samples and provides a link to
download the complete trace.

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
