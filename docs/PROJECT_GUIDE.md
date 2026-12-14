# Wildlife Watch Zone

Wildlife Watch Zone monitors a webcam, authorized RTSP stream, or recording on a local CPU. It marks people and supported animals and saves watch-zone and virtual-fence alerts for review. [IEEE Access base paper](https://doi.org/10.1109/ACCESS.2024.3406585)

For the plain-English walkthrough, current flows, and a map of the code, see [How Wildlife Watch Zone works](HOW_IT_WORKS.md).

## How the project evolved

1. **Simulated fence prototype.** YOLO drew animal boxes and a dashboard showed a simulated fence response.
2. **Software-only monitoring.** Webcam, RTSP, and paced replay gained a virtual watch zone, local alerts, and annotated media. [CPU-only monitoring commit](https://github.com/koushikpranank/wildlife-watch-zone/commit/69256ac)
3. **Marked detail and lower CPU use.** Public footage tests informed the detail crop, lower frame rate, ONNX option, and dashboard changes. [Marked detail commit](https://github.com/koushikpranank/wildlife-watch-zone/commit/394db24)
4. **Individual exit alerts.** The app gained numbered animal tracks, a custom boundary, an optional edge guide, and saved exit evidence. [Boundary tracking commit](https://github.com/koushikpranank/wildlife-watch-zone/commit/4de9d43)
5. **Full-recording evaluation.** Hand-labeled tracks and exits support comparisons of recall, false alarms, identity switches, and delay. [Crossing benchmark](CROSSING_STUDY.md)

The current extensions add an interactive fence editor with image-edge
alignment, adaptive boundary arming, overlapping grid scans, named custom
detectors, isolated headless feed workers, a soak-test harness, and optional
asynchronous alert delivery. [Operations guide](OPERATIONS.md)

The explainable surveillance build uses one React and TypeScript dashboard
served by the local FastAPI app. Photos save one decision record. Offline
recordings and live monitoring retain a timestamped trace for each analyzed
sample. The dashboard shows a readable decision timeline and lets the operator
open each sample's boxes, track state, and rule evidence.
[Setup, architecture, and validation](EXPLAINABLE_SURVEILLANCE.md)

The React dashboard now shows a four-stage input → detection → decision →
evidence flow, a setup checklist, and clear help for the difference between a
watch-zone presence alert and a tracked fence-crossing alert. The checklist
warns when an input, polygon, or watch-zone bound needs attention.

A separate night detector pilot compares fine-tuned bear and deer weights with
the current model using labeled crossings, wildlife alerts, CPU, and RAM.
[Night and distant-animal model pilot](NIGHT_MODEL_PILOT.md)

The latest held-out test compares the expanded cattle-negative candidate with
the active model on fresh cattle and infrared clips.
[Fresh night and cattle validation](FRESH_NIGHT_CATTLE_VALIDATION.md)

On the five-session regression set, COCO alone caught **3/5 exits** and
COCO with the optional fence supplement caught **5/5**. The supplement
recovered the roe deer and infrared Andean bear and increased CPU and
memory use. Longer unseen-site footage and target Windows PC tests are
still needed.
[Footage collection and labeling guide](DATA_COLLECTION_AND_LABELING.md) ·
[Fence supplement benchmark](CROSSING_STUDY.md#fence-scheduled-bear-and-deer-supplement)

## Architecture

```mermaid
flowchart LR
    A["Webcam, RTSP, or paced replay"] --> B["Capture worker keeps the newest frame"]
    C["Uploaded photo or video"] --> D["Offline media processor"]
    B --> E["CPU YOLO detection"]
    D --> E
    E --> F["Full-frame boxes and optional live detail crop"]
    F --> G["Watch-zone presence rules"]
    F --> H["Optional fence tracking and alerts"]
    G --> I["Dashboard or terminal, CSV log, and image evidence"]
    H --> I
    G --> J["Decision trace with model scores and rule votes"]
    H --> J
```

The live worker can skip older frames when it falls behind. The offline path produces annotated media and presence intervals. Use **Live monitor → Replay a recording** to exercise live exit rules on a file.

| Region | Role |
| --- | --- |
| Blue watch zone | Checks whether a detection's bottom-center point is inside the monitored rectangle. Video presence uses three of the last five sampled frames by default, including the current frame. A person can change the status immediately. |
| Violet detail area | Adds a time-budgeted crop scan with an optional overlapping grid or wide-plus-grid layout. |
| Mint fence | Uses two qualifying inside observations to confirm person presence. Standard exits require two qualifying outside observations for a track already confirmed inside. Adaptive mode and the lower-edge person rule handle specific visible crossing patterns. |

Draw the mint fence over a reference frame by clicking points in order, or enter
the coordinates as percentages. The optional MegaDetector review pass
can mark a possible animal in dim scenes or on bright IR footage in Infrared
mode. The primary detection and tracking rules determine alerts.
[Implementation guide](IMPLEMENTATION.md) · [Night and CCTV examples](NIGHT_AND_CCTV_VALIDATION.md)

## Technology stack

| Technology | Role |
| --- | --- |
| Python, NumPy | Application logic, tracking, frame data, and benchmarks |
| React, TypeScript, Vite | Single web dashboard, interactive fence drawing, track view, and decision timeline |
| FastAPI, Uvicorn | Local API and static dashboard host for camera, upload, and decision data |
| Ultralytics, YOLOv8n, PyTorch | Default detector, training, and model export |
| ONNX Runtime | CPU inference for exported models |
| OpenCV, FFmpeg | Video capture, decoding, resizing, and evidence rendering |
| Pillow, PyYAML | Training image preparation and configuration |
| psutil, CSV, JPEG, JSON | Resource measurements, alert logs, evidence, and benchmark results |
| Git, GitHub Actions, unittest | Version history and automated checks |

The app uses general-purpose COCO-pretrained YOLOv8n weights. The wildlife mapping includes elephant, bear, zebra, and giraffe. The YOLO11n pilots used labeled Open Images data for cattle, sheep, and people, with 60 or 124 training images and separate sets of 24 validation and 36 test images. YOLOv8n remains the first deployment candidate. [Class mapping](../config.yaml) · [Training and comparison](BOUNDARY_MODEL_REPORT.md)

## Works vs. limits

| Works | Limits |
| --- | --- |
| **Media:** Photo and video annotation, paced replay, and local alert evidence work. | **Dashboard capacity:** Each dashboard process supports one live feed. |
| **Camera input:** A built-in Mac webcam delivered a moving preview. A localhost H.264 test confirmed an alert, outage detection, and reconnect. | **Camera hardware:** Physical deployment CCTV equipment still needs testing. |
| **Person alerts:** A staged ONNX replay confirmed a person inside and exiting under the same track ID. | **Camera angles:** Real person crossings need testing at the installation site. |
| **Night exits:** The optional compact infrared fence detector recovered the compressed Peru bear exit. | **Night coverage:** The compact detector reports a generic animal. The compressed replay is one camera sequence. |
| **Cattle detail:** The original marked crop improved recall on the same 39 labeled cattle from **17/39 to 24/39**. | **Grid trade-off:** One wide-plus-grid audit found one of four very small cattle that the original layout missed, while matching **18/39** overall. |
| **Crossing alerts:** The optional fence supplement recovered both missed exits for **5/5** on the five-recording replay. | **COCO-only detection:** The distant roe deer and infrared Andean bear were still missed by the baseline. |
| **Replay evidence:** A separate ONNX replay logged both zebra exits. | **False alarms:** The 132.96-second benchmark is too short to estimate a field false-alarm rate. |
| **CPU inference:** ONNX lowered CPU and RAM use in the cattle replay on the test Mac. | **Target performance:** Sustained CPU and memory use on older Windows PCs, Raspberry Pi, and CCTV servers remains unmeasured. |
| **Headless feeds:** Each configured feed gets an isolated process and its own resource and alert logs. | **Server capacity:** Concurrent camera capacity depends on measurements on the intended machine. |
| **External alerts:** Webhook or command delivery can be enabled while keeping local evidence. | **External reliability:** Delivery is best effort when a receiver is slow or unavailable. |
| **Sustained load:** The harness loops known-empty and mixed footage and reports resource use and the empty-footage false-alarm rate. | **Field exposure:** Repeated footage is a stress test. Field false-alarm rates require independent site recordings. |
| **Explanation:** Decision traces show the model scores, positions, confirmation rules, and selected image passes. | **Model interpretation:** Photo masking measures how scores respond to individual masks. Detections still depend on the model's training and the visible evidence. |
| **Offline tiles:** The new 640 px overview plus tiles matched **34/39** cattle against **24/39** for the same overview on three labeled frames. | **Processing cost:** Exhaustive tiles add six extra passes per sample by default. Live processing uses a bounded crop budget. |

The adaptive specialist rerun logged zero unmatched exit alarms across 132.96 seconds,
but this short exposure cannot estimate a dependable field false-alarm rate.
Two concurrent replay processes and a 15-second looping soak passed on the test
Mac. Longer Windows and Raspberry Pi tests remain open.

The dashboard writes alerts, JPEG evidence, and `decisions.jsonl` to `outputs/watch-zone/live/<run>/` from the repository root. The UI displays a bounded recent timeline and the full JSON Lines file is downloadable. [Cattle detail results](MARKED_DETAIL_REPORT.md) · [Crossing results](examples/crossing-study/results.json)

## Quick demo

1. Follow the [setup guide](../README.md), then open **Live monitor → Replay a recording**.
2. For the cattle clip, compare with **Scan small subjects when budget allows** enabled.
3. For the zebra clip, use the [test boundary](BOUNDARY_MODEL_REPORT.md#repeat-the-setup) to show track IDs and saved exit evidence.

Use the [headless requirements](../requirements-edge.txt), [operations guide](OPERATIONS.md), and [crossing benchmark](CROSSING_STUDY.md) for CPU-only evaluation.
