# Wildlife Watch Zone

Wildlife Watch Zone monitors a webcam, authorized RTSP stream, or recording on a local CPU. It marks people and supported animals and saves watch-zone and virtual-fence alerts for review. [IEEE Access base paper](https://doi.org/10.1109/ACCESS.2024.3406585)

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

The explainable surveillance build adds a React dashboard and a decision
inspector. Photos save one decision record. Offline recordings save a
timestamped trace for every analyzed sample. Live alerts save a trace alongside
their CSV entry and JPEG evidence. [Setup, architecture, and validation](EXPLAINABLE_SURVEILLANCE.md)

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

The live worker can skip older frames when it falls behind. The offline path produces annotated media and presence intervals. Use **Monitor → Replay recording** to exercise live exit rules on a file.

| Region | Role |
| --- | --- |
| Blue watch zone | Checks whether a detection's bottom-center point is inside the monitored rectangle. Video presence uses three of the last five sampled frames by default, including the current frame. A person can change the status immediately. |
| Violet detail area | Adds a time-budgeted crop scan with an optional overlapping grid or wide-plus-grid layout. |
| Mint fence | Uses two qualifying inside observations to confirm person presence. Strict exits require two qualifying outside observations for a track already confirmed inside. Adaptive mode can qualify a high-confidence late crossing. |

Draw the mint fence over a reference frame, drag corners into place, or review
a suggested alignment to a nearby edge. The optional MegaDetector review pass
can mark a possible animal in dim scenes or on bright IR footage in Infrared
mode. The primary detection and tracking rules determine alerts.
[Implementation guide](IMPLEMENTATION.md) · [Night and CCTV examples](NIGHT_AND_CCTV_VALIDATION.md)

## Technology stack

| Technology | Role |
| --- | --- |
| Python, NumPy | Application logic, tracking, frame data, and benchmarks |
| Streamlit, JavaScript, pandas | Local dashboard, interactive fence drawing, and alert tables |
| React, Vite, FastAPI | Dashboard with decision inspection, media playback, and a local API |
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
| **Night review:** MegaDetector marked possible animals in the compressed Peru bear clip and three other infrared sequences. | **Night alerts:** Heavy compression removed the confirmed Peru bear alert. Presence-only review does not trigger an exit. |
| **Cattle detail:** The original marked crop improved recall on the same 39 labeled cattle from **17/39 to 24/39**. | **Grid trade-off:** One wide-plus-grid audit found one of four very small cattle that the original layout missed, while matching **18/39** overall. |
| **Crossing alerts:** Strict YOLOv8n retained **3/5** exits. Adaptive mode reached **4/5**, including the infrared bear. | **Missed exits:** The distant roe deer still needs suitable model coverage. |
| **Replay evidence:** A separate ONNX replay logged both zebra exits. | **False alarms:** The 132.96-second benchmark is too short to estimate a field false-alarm rate. |
| **CPU inference:** ONNX lowered CPU and RAM use in the cattle replay on the test Mac. | **Target performance:** Sustained CPU and memory use on older Windows PCs, Raspberry Pi, and CCTV servers remains unmeasured. |
| **Headless feeds:** Each configured feed gets an isolated process and its own resource and alert logs. | **Server capacity:** Concurrent camera capacity depends on measurements on the intended machine. |
| **External alerts:** Webhook or command delivery can be enabled while keeping local evidence. | **External reliability:** Delivery is best effort when a receiver is slow or unavailable. |
| **Sustained load:** The harness loops known-empty and mixed footage and reports resource use and the empty-footage false-alarm rate. | **Field exposure:** Repeated footage is a stress test. Field false-alarm rates require independent site recordings. |
| **Explanation:** Decision traces show the model scores, positions, confirmation rules, and selected image passes. | **Model interpretation:** Photo masking measures how scores respond to individual masks. Detections still depend on the model's training and the visible evidence. |
| **Offline tiles:** The new 640 px overview plus tiles matched **34/39** cattle against **24/39** for the same overview on three labeled frames. | **Processing cost:** Exhaustive tiles add six extra passes per sample by default. Live processing uses a bounded crop budget. |

Verification passed **32 unit tests**, including the original 13. Both strict models
reproduced their original exit counts and zero false alarms on the five recordings.
The adaptive run also logged zero false alarms over those same 132.96 seconds.
Two concurrent replay processes and a 15-second looping soak passed on the test
Mac. Longer Windows and Raspberry Pi tests remain open.

The dashboard writes alerts and JPEG evidence to `outputs/watch-zone/live/<run>/` from the repository root. [Cattle detail results](MARKED_DETAIL_REPORT.md) · [Crossing results](examples/crossing-study/results.json)

## Quick demo

1. Follow the [setup guide](../README.md), then open **Monitor → Replay recording**.
2. For the cattle clip, select **Low power → Detail area → Lower third** and enable overlapping tiles.
3. For the zebra clip, use the [test boundary](BOUNDARY_MODEL_REPORT.md#repeat-the-setup) to show track IDs and saved exit evidence.

Use the [headless requirements](../requirements-edge.txt), [operations guide](OPERATIONS.md), and [crossing benchmark](CROSSING_STUDY.md) for CPU-only evaluation.
