# How Wildlife Watch Zone works

Wildlife Watch Zone looks at photos or camera footage, finds people and supported animals, and reports what happened. It can say **“wildlife is in the watch zone”** or **“the same tracked subject crossed out of the virtual fence.”** Each alert carries enough context to review the decision. The system runs on the computer connected to the camera. The fence is a shape drawn on the picture, and its response is a software alert.

## 1. System architecture

```mermaid
flowchart LR
    subgraph Browser["Operator's browser"]
        UI["React dashboard<br/>Live monitor, photo review, recording review"]
    end
    subgraph Host["Camera computer"]
        API["FastAPI served by Uvicorn"]
        Live["LiveSession<br/>Latest-frame capture and timed analysis"]
        Offline["Offline jobs<br/>Analyze an uploaded photo or recording"]
        Model["CPU YOLO detector<br/>Boxes, labels and scores"]
        Rules["Python decision rules<br/>Watch zone and optional fence tracker"]
        Files["Local outputs<br/>JPEG, CSV, JSON and annotated video"]
    end
    Cam["Webcam, authorized CCTV/RTSP<br/>or paced recording replay"] --> Live
    UI <-->|"Settings, uploads, status and results"| API
    API --> Live
    API --> Offline
    Live --> Model
    Offline --> Model
    Model --> Rules
    Rules --> Files
    Files --> API
    Rules -.-> Hook["Optional webhook or local command"]
    Manifest["Hand-labeled crossing manifest"]
    Manifest --> Eval["Command-line benchmark"]
    Eval -.->|"Replays the same footage"| Live
```

**Think of it as three jobs.** YOLO answers *what and where*. The tracker answers *which subject is still the same one*. The rules answer *whether that observation qualifies as a status or alert*. React displays those results and lets you set up the next run.

The dashboard handles one live feed per server process. For several independent feeds, the headless runner starts one process per feed and writes separate alert and resource logs. The capture worker runs on the host computer, so refreshing the browser does not stop it. [Dashboard API](../app/dashboard_api.py) · [Operations guide](OPERATIONS.md)

In a headless run, the flow is **camera configuration → one worker per feed → per-feed alert log and resource report**. The diagnostic command measures a single webcam, stream, or replay. The soak test loops footage to measure how the worker behaves over a longer run. [Camera diagnostics and Windows setup](CAMERA_REVIEW_WORKFLOW.md)

## 2. Which screen does what?

| Screen | What you do | What you get |
| --- | --- | --- |
| **Live monitor** | Pick the host webcam, an authorized CCTV stream, or **Replay a recording**. Set the watch zone and optional fence. | Preview, track IDs, quality warnings, alerts, and a timeline of sampled decisions. |
| **Photo review** | Upload one image. Optionally turn on detail crops or the sensitivity check. | An annotated image, activity CSV, and a JSON explanation. |
| **Recording review** | Upload a video and optionally set a virtual fence and analysis rate. | An annotated recording, a wildlife timeline, fence events, and per-sample explanations you can inspect while seeking. |
| **Camera profiles and tuning** | Save a name for a camera setup with its regions, model, confidence settings, and analysis rate. | A reusable setup saved on the camera computer. Configured streams use a server-side secret reference. |

**Recording review** processes a file and produces an output video. **Replay a recording** in **Live monitor** plays it at its original pace through the live worker, so it exercises live alerts and frame skipping.

## 3. Live camera flow

```mermaid
flowchart TD
    A["Read camera or replay frame"] --> B["Keep the newest available frame"]
    B --> C["Analyze at the chosen rate"]
    C --> D["Check brightness, detail and camera view"]
    D --> E["Run YOLO on the full frame"]
    E --> F{"Is an extra scan enabled and within budget?"}
    F -->|"Detail crop"| G["Run the detector on a smaller region"]
    F -->|"Optional night review"| R["Show possible-animal markers for review"]
    F -->|"No"| H["Use the full-frame result"]
    G --> I["Map boxes back to the original image"]
    H --> J["Watch-zone status and fence tracking"]
    I --> J
    R --> H
    J --> K["Show preview and write decision trace"]
    J --> M{"Did an enabled alert qualify?"}
    M -->|"Yes"| N["Save event and available JPEG evidence"]
    M -->|"No"| O["Read the next frame"]
    N --> O
```

1. **Capture.** OpenCV reads the camera or file. An RTSP feed is a network camera stream that the host must be authorized to access. Capture keeps the newest frame, which limits delay if analysis falls behind.
2. **Sample.** The dashboard's **Low power** preset targets **3 analysis frames per second**. **Balanced** targets **5**. Both use a **416-pixel** detector input by default and update the preview at a separate target rate of **2 FPS**. Analysis can run slower if the hardware cannot keep up.
3. **Check the view.** The system measures brightness, contrast, and fine detail. In live mode it also looks for sustained changes from a reference view. Very low visibility can reset fence tracks. Blur, obstruction, and camera movement warnings help you decide when to check the camera.
4. **Detect.** The full frame yields boxes, labels, and scores. An optional detail crop gives small subjects more pixels in the model input. Live scans have a rate limit and a time budget. Track-directed mode looks around an existing uncertain track near the fence. A crop cannot restore detail the camera never captured.
5. **Decide and save.** The code evaluates presence and fence rules separately. Every analyzed sample gets a decision trace. Enabled alerts are saved, and recent alerts appear in the dashboard.

**Camera interruptions.** The worker checks whether frames are fresh and tries to reconnect when the source stops delivering frames. It resets tracking across interruptions so a subject before a disconnect cannot be treated as the same continuing crossing afterward. [Live capture](../src/live_capture.py) · [Live worker](../src/live.py) · [Scan and quality code](../src/live_detector.py)

**What goes into the model.** In the ONNX path, OpenCV resizes and pads the frame without stretching it, puts the colors in the model's expected order, and scales pixel values. After inference, the app filters low scores and overlapping duplicate boxes, then converts the remaining boxes back to the original frame coordinates. This is how a small model input still produces correctly positioned marks on the larger camera image. [ONNX inference code](../src/onnx_detector.py)

## 4. How the watch zone and fence decide

| Rule | Plain-English meaning | How it works |
| --- | --- | --- |
| **Blue watch zone** | “What is present inside this rectangle?” | Tests the bottom center of a detection box. An animal category normally needs to qualify in three of the last five analyzed video frames and be visible in the current sample. A qualifying person can change the status immediately. A photo uses one observation. |
| **Mint virtual fence** | “Did this same subject move out of the area?” | Assigns a temporary number and matches boxes across sampled frames. It checks where a point on each box falls relative to the polygon. For animals the point is the bottom center. Close-up person tracking uses the box center by default. |
| **Violet detail area** | “Where should the model take another look?” | Defines an optional area for extra detection passes. It can cover a section of the watch zone where distant animals often appear. The crop itself has no alert rule. |

```mermaid
flowchart TD
    A["Track for a selected group"] --> B{"Enough qualifying observations inside?"}
    B -->|"No"| C["Keep tracking"]
    B -->|"Yes"| D["Track eligible for an exit<br/>Save confirmed-inside image in live mode"]
    D --> E{"What did the same track do next?"}
    E -->|"Still inside or near the edge"| F["Continue observing"]
    E -->|"Lost or hidden"| G["Wait for new evidence or let the track expire"]
    E -->|"Outside with enough evidence"| H["Confirm PERSON EXIT or ANIMAL EXIT"]
    H --> I["Save exit image and link the earlier image when available"]
```

The usual fence rule takes **two qualifying inside observations** and **two qualifying outside observations**. A narrow buffer around the fence keeps small movements on the line from counting as crossings. Adaptive mode can use a stronger near-edge trajectory when the usual sequence is incomplete. In close-up person tracking, a separate rule handles a person moving down while the camera crops the bottom of the box. It uses a visible lower point on the same previously confirmed track when that point clearly crosses the fence. A track disappearing on its own produces no exit.

**Example.** Person #7 stands inside the polygon and is confirmed inside. The app saves that annotated image. When #7 crosses out and the exit qualifies, the app saves the outside image and shows both in **Confirmed alerts**. The live preview can highlight the event in red. With browser permission, the open dashboard can also issue a desktop notification. The paired images show *when the system confirmed each state*. The inside image may show a person already inside at startup.

**What the explanation shows.** The inspector records the model score, detection box, track number, position relative to the fence, and the rule that triggered. The photo sensitivity option can cover small parts of a box and rerun the detector to see how the score changes. That experiment helps inspect a prediction. It does not give a complete account of what the neural network learned. [Tracking rules](../src/animal_tracks.py) · [Decision evidence](../src/explain.py)

## 5. Photo and recording processing

```mermaid
flowchart TD
    A["Upload media"] --> B["FastAPI creates an offline job"]
    B --> P["Photo<br/>Read one image"]
    B --> V["Recording<br/>Read sampled frames in order"]
    P --> D["Full-frame YOLO and optional overlapping tiles"]
    V --> D
    D --> E["Map and merge boxes, then apply the watch-zone rule"]
    E --> F["Photo<br/>Annotated JPEG and one explanation"]
    E --> G["Recording<br/>Optional fence tracking on each sample"]
    G --> H["Annotated video, events and per-sample explanations"]
    F --> R["Review or download in the dashboard"]
    H --> R
```

Offline detail mode can inspect more tiles than the live mode because it is processing a saved file. A photo can show a subject in a zone, but a crossing takes observations across time. [Photo and recording pipeline](../src/pipeline.py)

## 6. Technologies and how we use them

| Technology | What it does here |
| --- | --- |
| **React** | Builds the browser screens, forms, status panels, evidence cards, and timeline. |
| **TypeScript / TSX** | Defines the shape of alerts, frame results, and settings so the UI can handle them consistently. TSX combines React markup with TypeScript. |
| **CSS and SVG** | CSS styles the dashboard. SVG draws fence points and polygons over the reference picture. |
| **Node.js, npm, and Vite** | Install frontend dependencies and compile the UI into static files. The Python server serves the built files during normal operation. |
| **Python** | Runs the app's camera, detection, tracking, decision, logging, and evaluation code. |
| **FastAPI, Pydantic, and Uvicorn** | FastAPI exposes local routes for setup, uploads, preview and results. Pydantic validates settings. Uvicorn runs the server. |
| **OpenCV and FFmpeg** | Read and decode camera frames or media, resize and crop frames, measure image quality, draw overlays, and encode output. OpenCV uses FFmpeg where the capture or codec backend supports it. |
| **NumPy** | Represents frames and model inputs as arrays and handles numeric operations on pixels and boxes. |
| **YOLOv8n and COCO** | YOLOv8n is the small object detector used by default. COCO is the dataset that supplied its pretrained classes. The model returns a box, raw label, and score for each detection. |
| **Ultralytics and PyTorch** | Load and run the default `.pt` model, fine-tune a candidate on labeled data, and export weights for CPU use. |
| **ONNX and ONNX Runtime** | ONNX is the exported model format. ONNX Runtime runs a compatible dynamic detector export on the CPU without loading PyTorch for inference. |
| **Pillow and PyYAML** | Pillow helps prepare training images. PyYAML reads `config.yaml`, which stores model, threshold, and camera defaults. |
| **psutil** | Measures worker CPU and process memory in the dashboard, headless diagnostics, and benchmarks. |
| **JPEG, CSV, JSON and JSON Lines** | JPEG stores annotated evidence. CSV stores alert or activity rows. JSON stores individual explanations and manifests. JSON Lines stores one decision per analyzed sample. |
| **Browser Notifications API** | Shows a desktop notification for new confirmed fence events while the dashboard is open and permission is granted. |
| **Git, GitHub Actions, and unittest** | Git tracks source changes. The repository workflow runs Python checks and builds the frontend on GitHub. Unit tests check behavior such as tracking and score rules with controlled inputs. |

### Where to find the main functions

| What you want to understand | Main entry point or module |
| --- | --- |
| Website screens, fence editor, and visual explanations | [main.tsx](../frontend/src/main.tsx), [Fence.tsx](../frontend/src/Fence.tsx), [Decision.tsx](../frontend/src/Decision.tsx) |
| Saved camera profiles | [CameraProfiles.tsx](../frontend/src/CameraProfiles.tsx) |
| How requests start work or return evidence | [dashboard_api.py](../app/dashboard_api.py) |
| Loading a fence reference frame | `reference_image()` in [reference.py](../src/reference.py) |
| Selection of the model and conversion of frames into boxes | `build_detector()` in [detector.py](../src/detector.py), `OnnxDetector.detect()` in [onnx_detector.py](../src/onnx_detector.py) |
| Keeping the latest frame and running real-time analysis | `LatestFrameCapture` in [live_capture.py](../src/live_capture.py), `LiveSession` in [live.py](../src/live.py) |
| Extra detail scans and optional specialist predictions | `ZoneDetector` in [live_detector.py](../src/live_detector.py), `SpecialistSupplement` in [specialist.py](../src/specialist.py) |
| Deciding presence, matching IDs, and checking crossing points | `inspect_frame()` in [pipeline.py](../src/pipeline.py), `TemporalConfirmer` in [confirm.py](../src/confirm.py), `AnimalTracker` in [animal_tracks.py](../src/animal_tracks.py), [boundary.py](../src/boundary.py) |
| Reviewing a photo or recording | `process_image()` and `process_video()` in [pipeline.py](../src/pipeline.py) |
| Exporting or delivering alerts | [live.py](../src/live.py), [event_log.py](../src/event_log.py), [alert_hook.py](../src/alert_hook.py) |
| Running or measuring a camera without a browser | [run_live.py](../scripts/run_live.py), [run_feeds.py](../scripts/run_feeds.py), [camera_diagnostics.py](../scripts/camera_diagnostics.py), [soak_test.py](../scripts/soak_test.py) |
| Comparing models and diagnosing misses | [evaluate_crossings.py](../scripts/evaluate_crossings.py), [crossing_metrics.py](../scripts/crossing_metrics.py), [crossing_review.py](../scripts/crossing_review.py) |

## 7. Model training and research evaluation

```mermaid
flowchart LR
    A["Existing COCO weights"] --> D["Fine-tune a separate candidate"]
    B["Labeled day and night images<br/>Bear and deer boxes, plus background"] --> C["Prepare YOLO training and validation splits"]
    C --> D
    D --> E["Export candidate as ONNX"]
    F["Complete recordings from other sites<br/>Human-labeled tracks and crossings"] --> G["Replay baseline and candidate on the same footage"]
    E --> G
    G --> H["Compare missed exits, false alerts, ID switches,<br/>alert delay, CPU and RAM"]
    H --> I["Choose a model after checking results on the target computer"]
```

- **Active detector.** The configured default uses COCO-pretrained `yolov8n.pt`. A configured ONNX export can run on the same CPU pipeline. The class map assigns **person** to people, **cow, sheep, and horse** to the project's livestock group, and **elephant, bear, zebra, and giraffe** to wildlife. Exact supported classes depend on the active weights and mapping. Deer is absent from the default map. [Current settings](../config.yaml)
- **Night candidate.** Experiments initialized a small bear/deer detector from COCO weights and fine-tuned it using public camera-trap and image data. Sources included ENA24 and later WCS and Open Images. A later training round included infrared examples and cattle-only **hard negatives** to teach the specialist that cattle are background for its bear/deer task. The data preparation pairs images with box labels or empty label files. Experiments resized inputs and froze early model layers in some runs. The **832** setting refers to a tested inference resolution. [Training pilot](NIGHT_MODEL_PILOT.md) · [Fresh night and cattle validation](FRESH_NIGHT_CATTLE_VALIDATION.md)
- **Optional night review.** MegaDetector can flag a possible animal for an operator if the optional review checkpoint is installed. The experimental bear/deer specialist is a separate detector that can propose species boxes in configured comparisons. The candidate remains separate from the default COCO path. [Night examples](NIGHT_AND_CCTV_VALIDATION.md)
- **Two kinds of labels.** Training uses boxes and class labels on images. Crossing evaluation uses full video sessions with a stable ID per subject, hidden periods, fence geometry, and the time interval between the last inside frame and first outside frame. Keep entire sites separate for the final evaluation.
- **What the comparison measures.** The default tracker uses predicted movement and box overlap to keep IDs stable. The review tool can compare it with a simpler overlap tracker and with track-directed crops. It checks whether the right track raised the alert near the labeled time. Its error report suggests whether a box was missing, the track broke, or the fence rule or alert timing needs review. [Crossing review workflow](CAMERA_REVIEW_WORKFLOW.md#review-errors-and-compare-options)
- **What has been measured.** In one five-session benchmark rerun, both COCO and COCO with the specialist matched **3 of 5** labeled exits. The short 832 presence pilot found a bear and deer alert, but matched only **3 of 14** labeled deer boxes at the selected settings and used more CPU and RAM than the baseline. These are pilot results. Long tests and measurements on the intended older Windows PC remain open. [Crossing study](CROSSING_STUDY.md) · [Model switch criteria](MODEL_SWITCH_GATE.md)

## 8. Walk through a demo

1. Follow the [local setup](../README.md#run-locally) and open **Live monitor**.
2. Select **Host webcam**, or **Replay a recording** for an already available file. Open **Load reference frame**, then **Open fence editor**. Click points in order around the inside area. Leave room on both sides of the line.
3. Keep **People** selected for a webcam demonstration. Start the feed, stand clearly inside until **Person in fence** appears, then move clearly outside while staying visible. Watch the same track number across frames.
4. Open **Confirmed alerts** and select the exit. Compare the two images and read the **Decision details**. The live session writes files under `outputs/watch-zone/live/<run>/`, including `alerts.csv`, per-alert JPEG/JSON, and `decisions.jsonl`.
5. To evaluate a recording, prepare a reference manifest with labeled tracks and exit times. The benchmarking and Windows diagnostic commands are in the [camera review workflow](CAMERA_REVIEW_WORKFLOW.md).

**A short way to explain it in a presentation.** “Our camera sends frames to a local computer. YOLO draws boxes around supported subjects, the tracker follows each subject across frames, and the fence rules decide when to alert. We save the images and reasons for review, then measure the accuracy and resource cost on labeled recordings.”
