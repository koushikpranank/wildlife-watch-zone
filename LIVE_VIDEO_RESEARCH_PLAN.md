# CPU-only wildlife intrusion alerts from live camera feeds

**Project proposal and evidence review · 9 December 2026**

**Proposed paper title** — Budgeted Wildlife Intrusion Event Detection from Fixed Farm Cameras Under Low Light and Video Compression

## Problem statement

Farms may already have cameras that can show wildlife entering vulnerable areas, but reviewing continuous video manually is slow. Automated detection can miss distant animals when they occupy only a small part of a frame or when lighting, motion blur, and video compression hide details. Running a larger model on every frame can also make alerts arrive too late on an inexpensive CPU. This project will develop a software-only system that reads a USB webcam or a compatible CCTV feed, detects wildlife within a user-defined area, and issues timely, timestamped alerts with visual evidence. It will test whether selective high-resolution processing and short-term tracking improve wildlife event recall on unseen night and low-quality footage while keeping false alerts and processing latency within a defined CPU budget.

**Research question** — At the same measured CPU budget, does a quality-aware watch-zone detector find more genuine nighttime wildlife events than fixed full-frame detection, without raising the false-alert rate?

**USP for the presentation** — Turn an existing camera feed into a local, evidence-backed wildlife alert. The system spends extra CPU time where the scene needs detail and tells the reviewer when a feed is stale or too unclear to assess. The study measures the price of that extra detail in milliseconds, missed events, and false alerts.

## What the IEEE base paper establishes

Reddy et al., *IEEE Access*, 2024, pp. 77707–77723, proposed EvoNet for low-resource animal classification as part of a system that included a laser trigger, boundary AI cameras, and a surveillance rover. The paper describes 4,445 images across 20 classes, a reported 80/20 split, and 224 × 224 inputs. Table 4 reports **96.72% training accuracy and 91.47% validation accuracy** for EvoNet with attention. Section VI reports **91.17%** in a timing evaluation described using 634 images, and reports a compressed model of **1.63 MB at 90.1% accuracy** after pruning and quantization. Treat the image-evaluation timing separately from source-to-alert latency on a continuous stream. [Reddy et al., DOI 10.1109/ACCESS.2024.3406585](https://doi.org/10.1109/ACCESS.2024.3406585)

Table 5 gives a practical reason to report recall and class counts. The elephant row has 31 true positives and 19 misses, giving **62% elephant recall** even though the one-vs-rest accuracy in that row is **96%**. The paper includes night examples, but I did not find separately reported night-event recall, false alerts per camera-hour, or a camera-held-out stream evaluation. The paper's stated 80/20 split and its 634-image timing evaluation are described separately. A direct replication would need the exact split and test-image list. [Base paper, Sections V–VI and Tables 4–5](https://doi.org/10.1109/ACCESS.2024.3406585)

The project takes the base paper's resource constraint and wildlife-monitoring setting forward. The proposed experiment measures localization, presence or entry in a marked area, and delivery of software alerts on continuous video. A classification result such as the base paper's 91.47% cannot be compared numerically with our event recall. If EvoNet weights and evaluation assets are available, compare it as a crop classifier behind the same detector. Otherwise cite it as related work and use runnable detector baselines.

## Related work, industry practice, and the remaining gap

| Source | What it establishes and how it shapes this project |
|---|---|
| Adami, Ojo, and Giordano, IEEE Access, 2021 | Edge YOLO and Tiny-YOLO for crop protection already exist, with comparisons on Raspberry Pi and Jetson-class systems. A small YOLO model on inexpensive hardware is an established baseline. [Paper](https://doi.org/10.1109/ACCESS.2021.3114503) |
| Whytock et al., Methods in Ecology and Evolution, 2023, and the TrailGuard BioScience field study, 2023 | Field deployments already use camera-based alerts for wildlife. They motivate measuring arrival time and operational failure, beyond individual image scores. Their capture and notification paths differ from a continuous webcam/RTSP worker, so published latencies should stay in study context. [Gabon field study](https://doi.org/10.1111/2041-210X.14036) · [TrailGuard field study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10580963/) |
| Akyon et al., IEEE ICIP, 2022, and Zhang et al., ECCV, 2022 | SAHI shows how slicing preserves small-object detail. ByteTrack shows how lower-confidence boxes can maintain tracks through partial occlusion. Both are baseline components. Their published dataset and speed results do not establish farm-CCTV CPU performance. [SAHI](https://doi.org/10.1109/ICIP46576.2022.9897990) · [ByteTrack](https://arxiv.org/abs/2110.06864) |
| Yoshida et al., ACM ICDCN Companion, 2026, and Sun et al., Ecology and Evolution, 2026 | Real night-IR footage and compact wildlife detectors are already active research. Yoshida et al. use motion history for binary classification. Sun et al. test an infrared benchmark and report deployment on a Jetson Nano. Neither evidence set answers our CPU-only continuous CCTV evaluation. [Night motion-history study, author copy](https://cocolab.jp/publication/files/202601_ICDCN_Yoshida.pdf) · [WS-YOLO](https://doi.org/10.1002/ece3.73927) |
| Two-Stage Wildlife Event Classification, Sensors, 2026 | This is a close comparison. It reports roughly four seconds from trigger to action command using a motion-triggered camera and an edge detection/classification cascade, with day and night evaluation. The proposed study needs to distinguish continuous video, dynamic CPU allocation, and independent event evaluation. [Paper](https://www.mdpi.com/1424-8220/26/4/1366) |
| SatoyamaCT, 2026 preprint | A recent night-IR crop-damage benchmark reports 12,642 expert-verified crops. It is useful evidence that night data and cross-region evaluation are active topics. Verify release access, labels, and reuse terms before choosing it. Crops alone do not supply full-stream event timestamps. [Preprint](https://arxiv.org/abs/2609.30278) |
| ONVIF, Frigate, and ONNX Runtime | Industry practice supports standardized IP camera inputs, local video analytics, lower-rate detection streams, and model compression with measured deployment trade-offs. Frigate already applies selective image processing in its detection pipeline. Generic CCTV support, cropping, and local alerts are product capabilities to compare against, not scientific novelty. [ONVIF Profile T](https://www.onvif.org/profiles/profile-t/) · [Frigate camera setup](https://docs.frigate.video/frigate/camera_setup/) · [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/quantization.html) |

**Promising contribution** — A scheduler that uses watch-zone location, frame quality, current track evidence, and a strict CPU time budget to decide when to inspect a native-resolution crop. Test it against a fixed crop schedule that spends the same processing time. The strongest result would show a repeatable improvement in deadline-qualified nighttime event recall on cameras and sites excluded from training. This review supports investigating that question. A claim that the approach is the first of its kind would require a broader novelty search and a precise comparison with the closest systems.

For the first implementation, keep a periodic full-frame pass at a fixed
cadence. Rank extra zone crops using inexpensive signals from validation data,
such as a small candidate box, a track that has briefly lost its detection, or
local contrast dropping while a candidate remains visible. Limit extra passes
with a measured compute allowance per second and a maximum acceptable frame
age. Compare against a periodic crop schedule under the same allowance, using
the same source frames, detector, and alert rule. This isolates whether the
scheduling decisions matter.

## Live software architecture

```mermaid
flowchart LR
    Webcam[USB webcam] --> Capture[Local CPU capture worker]
    RTSP[Authorized CCTV or NVR stream] --> Capture
    Replay[Timestamped recording replay] --> Capture
    Capture --> Latest[Newest frame and stream health]
    Latest --> Detect[Compact full-frame detector]
    Detect --> Budget[Conditional higher-detail zone pass]
    Budget --> Track[Track and confirm inside watch zone]
    Track --> Alert[Local alert with time and visual evidence]
    Alert --> UI[Dashboard and event export]
```

- **Input compatibility.** Start with one USB webcam, one authorized RTSP H.264 camera or network video recorder, and a video file for repeatable tests. An IP camera exposing a compatible stream can use the same worker. Add H.265 after measuring software decoding cost. Analog CCTV needs a digital video recorder or capture adapter with a compatible output. Cloud-only cameras need a supported feed from the vendor. Publish a tested matrix with model, firmware, codec, resolution, frame rate, and transport. [ONVIF profiles](https://www.onvif.org/profiles/) · [OpenCV Video I/O](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html) · [FFmpeg RTSP documentation](https://ffmpeg.org/ffmpeg-protocols.html#rtsp)
- **Live processing.** Run capture in the independent live worker so it continues between React dashboard refreshes. Keep the newest frame in a bounded buffer to avoid analyzing stale footage under load. Benchmark a fixed 5 analyzed fps first. Report actual analyzed fps, sampled or dropped frames, frame age, disconnects, and time to recover. Record receiver time with a monotonic clock. If camera timestamps are absent or unsynchronized, measure receiver-to-alert delay and separately measure camera-to-alert delay using an observable time reference.
- **Detection under a budget.** Start at 416 or 640 pixels full-frame. Compare fixed-size inference, a fixed schedule of overlapping zone crops, and an adaptive schedule that can use the original-resolution zone when it has usable detail. Remap crop boxes into source coordinates and merge duplicates before tracking. Keep periodic full-frame checks so a stationary animal or a failed motion trigger does not leave the scene unobserved. Cap extra work by measured frame age and CPU cost. Compare with the existing frame-count rule and a lightweight tracking baseline.
- **Alert rules.** Configure per-camera zones, target species or groups, confidence, minimum observed time, and duplicate suppression. Begin with `wildlife present`, `wildlife and person`, and `camera offline or view degraded` as distinct software events. Track-based entry is a separate event type that requires seeing the same track outside and then inside. An animal already present at startup can be reported as present. Save an event ID, camera ID, zone, start time, actual first alert time, model version, and representative frame or short clip. Keep any feed credentials out of shared URLs, logs, and research artifacts. Process authorized feeds and store evidence locally by default.
- **CPU-only deployment.** Keep the existing PyTorch YOLOv8n pipeline as a reproducible baseline. Export the strongest compact detector to FP32 ONNX and compare static INT8 using representative training or validation frames, including dark RGB and IR. Test ONNX Runtime CPU and, on suitable Intel hardware, OpenVINO on the CPU. Pin threads, versions, and input sizes. Benchmark accuracy and wall-clock performance together. Treat training resource requirements separately from deployment. The protocol can begin with CPU fine-tuning and frozen early layers. [ONNX Runtime static quantization](https://onnxruntime.ai/docs/performance/quantization.html) · [OpenVINO CPU device](https://docs.openvino.ai/nightly/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html)

## Night data and fine-tuning protocol

1. **Define a small local label set.** Start with `person`, `livestock`, and one or two locally relevant wild species for which the team can secure enough real footage. Freeze the taxonomy and the meaning of unknown wildlife. The current COCO mapping does not cover wild boar, nilgai, or deer. Human and livestock examples are essential for measuring false wildlife alerts.
2. **Separate three capture conditions.** Record daylight RGB, low-light RGB, and the CCTV camera's monochrome near-infrared mode if available. Record codec, resolution, frame rate, site, camera, and session. Include empty footage, stationary animals, headlights, insects near the lens, fog, compression artifacts, camera shake, and partially hidden animals. A darkened daylight clip is useful for a controlled test but cannot replace real night or IR footage. A webcam needs visible detail to classify an animal. Mark frames with insufficient evidence as degraded and measure how often the system needs review. [Night camera-trap study](https://doi.org/10.1145/3737611.3776961)
3. **Use public data for the right task.** Caltech Camera Traps and iWildCam/WILDS support cross-camera research. Check which subsets contain usable boxes, sequences, and licenses. Snapshot Serengeti has sequence-level labels and separately published boxes, so review frame labels before training a detector. ExDark can help test low-light behavior for supported categories such as people, but its categories do not cover our target crop-raiding wildlife. The Cattle Visual Behaviors dataset can supplement livestock footage. None of these substitutes for an independently labeled set of continuous farm-CCTV events. [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) · [WILDS](https://proceedings.mlr.press/v139/koh21a.html) · [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) · [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) · [Cattle Visual Behaviors](https://researchdata.edu.au/cvb-a-video-visual-behaviors/2593248)
4. **Split first, then sample frames.** Keep entire clips and recording sessions together. Hold out complete cameras and, where feasible, a complete site. Deduplicate and check public-data overlap before splitting. Label bounding boxes plus the first visible in-zone time, the last visible time, species or unknown, and people present. Have a second reviewer check ambiguous events. Record provenance and reuse terms and protect people and exact wildlife locations in shared data.
5. **Fine-tune in stages.** Verify the existing pretrained baseline first. Train on a balanced mix of real day, low-light RGB, IR, and common negatives. Use a conservative learning rate and compare freezing versus partially unfreezing the backbone. Apply downsampling, compression, motion blur, exposure change, and noise to training images only, with strengths based on the actual feeds. Compare real night fine-tuning with and without synthetic degradation. Compare simple contrast adjustment off and on. Keep it only if the detection and latency data support it. Choose the checkpoint and decision threshold on validation cameras, then freeze them before testing. Recheck day performance and person confusion after each change.

## Evaluation and proposed success criteria

| Question | Measurement |
|---|---|
| Does it find wildlife in time? | **Primary:** fraction of labeled night wildlife events matched to an alert within 2 seconds of the first visible in-zone observation. Missed and late events both fail this measure. Report ordinary event precision and recall as well. |
| How often does it interrupt the user? | Unmatched wildlife alerts per monitored camera-hour, duplicate alerts, and a separate rate on known-negative footage. Report livestock and person confusion separately. |
| What does the camera actually show? | Per-class detection precision, recall, mAP50–95, and small-object recall. Stratify by lighting, occlusion, stream resolution, and severe compression. Include unreadable cases and report review-required coverage. |
| Can a low-end CPU keep up? | p50 and p95 receiver-to-alert delay, separately measured camera-to-alert delay when available, actual analyzed fps, frame age, CPU use, process memory, reconnect time, and power only if instrumented. Include decoding, tracking, and alert delivery. |

Use one-to-one matching between alert intervals and independently labeled events from the same camera and zone. Set the temporal match rule and handling of simultaneous objects before opening the test set. Evaluate cohorts from compressed copies of the same recordings as paired observations. Compare differences with confidence intervals grouped by recording session or camera. Show denominators, per-site failures, and results on both readable footage and the complete operating set where appropriate.

**Proposed targets for a single feed** — Start with an inexpensive four-core CPU and 8 GB of RAM. Aim for at least five analyzed fps, a p95 receiver-to-alert delay of at most two seconds for matched events, and a gain of at least ten percentage points in deadline-qualified night-event recall over fixed 640-pixel full-frame inference at the same false-alert budget. An initial budget is at most 0.2 false alerts per camera-hour, to be agreed with the intended reviewers before the test. These are evaluation targets. Choose a camera and CPU configuration based on measured results, especially if short appearances occur between sampled frames.

For a small pilot, aim for several independent recordings with 30–50 wildlife events and 15–30 monitored negative hours. For a stronger submission, aim for multiple sites and camera models, approximately 100–200 independent held-out wildlife events spanning the night modes, and 30–60 negative camera-hours. These are planning ranges. Allocation should follow pilot variability, species availability, and the confidence interval needed for the paper. Test on a low-end x86 CPU and, if available, an ARM CPU. Limit compatibility and performance claims to tested hardware and feed types.

## Work plan and presentation

| Stage | Engineering work | Evidence before moving on |
|---|---|---|
| 1. Live baseline | Build webcam and authorized RTSP adapters, timestamped replay, a newest-frame buffer, start/stop controls, and a local alert view. Reuse the current watch-zone rules. | Show webcam and one real RTSP camera. Replay the same clip at source speed. Unplug/reconnect the feed and verify that the dashboard reports interruptions. |
| 2. Data and baseline | Agree target species and annotation rules. Collect day, night RGB, IR, and negative streams. Lock camera/site splits. Evaluate YOLOv8n and a compact wildlife detector such as MegaDetector for a shared animal-presence task. | Release a permitted manifest, label audit, and per-condition baseline. Compare species-level results only across compatible label sets. [MegaDetector model zoo](https://github.com/microsoft/Biodiversity/blob/main/docs/model_zoo/megadetector.md) |
| 3. Fine-tune and optimize | Compare pretrained, fine-tuned, and fine-tuned plus degradation training. Export FP32/INT8 and select a CPU runtime and model size on validation data. | Report latency and per-class accuracy together. Keep the strongest model that meets the selected operating point. |
| 4. Test the contribution | Compare full frame, fixed cropping, adaptive cropping at matched CPU cost, then add tracking as a separate change. Run uninterrupted and reconnect tests on the low-end machine. | Produce held-out day/night tables, false-alert rates, latency distributions, and error examples. |
| 5. Demo and paper | Package code, versions, configurations, split manifests, and permitted clips. Present live feed, day/night test clips, and failures. | A reproducible artifact and claims backed by independent results. |

Start camera access and data collection alongside Stage 1. A first project
schedule could allocate weeks 1–2 to live ingestion and labeling setup, weeks
3–4 to dataset preparation and validation, weeks 5–6 to CPU experiments, and
weeks 7–8 to held-out evaluation and writing. Recording enough independent
night events is the main dependency and may extend the timeline.

**Demo sequence.** Start with a normal webcam preview and a real CCTV source. Replay labeled day and IR events. Show the virtual zone, alert timestamp, event evidence, and a degraded or disconnected feed indicator. Close with a chart of nighttime event recall versus p95 latency at a fixed false-alert budget. If wildlife footage is unavailable for a physical live demo, use the same worker in paced replay and label the source as recorded.

## What has been measured so far

The app analyzes uploaded media and now includes a CPU-only live worker for webcam, RTSP, and paced replay. See the [implementation and validation guide](docs/IMPLEMENTATION.md) for the exact capabilities and checks. The public-data pilot used 36 held-out still images. At the detection threshold, COCO weights correctly found 22 of 35 labeled cattle and the pilot fine-tune found 20 of 35. These data support keeping the pretrained baseline and collecting better-matched training footage. [Pilot report](docs/PUBLIC_DATA_PILOT.md)

I profiled the existing CPU detector on a 10-second public pasture recording at 1280 × 720 and 30 source fps. It sampled 50 distinct frames at 5 fps. On the Apple M4 Pro with two PyTorch inference threads, five warm-up passes and three repeats per frame size gave the following timings. The timed detector call included model preprocessing and postprocessing on predecoded frames. [Pasture footage source](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm)

| Model input | Timed calls | p50 | p95 |
|---|---:|---:|---:|
| 320 px | 150 | 9.02 ms | 9.82 ms |
| 416 px | 150 | 12.75 ms | 13.24 ms |
| 640 px | 150 | 21.10 ms | 25.13 ms |

Three complete offline runs at 640 pixels decoded the file, analyzed 50 frames, and wrote annotated video and a CSV in 5.93, 6.13, and 6.44 seconds. Runtime versions were PyTorch 2.13.0, Ultralytics 8.4.231, and OpenCV 4.13.0. This is a development-machine replay measurement. Physical-camera latency, accuracy at reduced input sizes, night performance, and sustained throughput on low-end hardware still require measurement. [Benchmark data](docs/examples/live-cpu-replay.json)

To repeat the protocol, transcode the first ten seconds of the public pasture
source to 1280 × 720 H.264 at the source frame rate, then use the included profiler.

```bash
python scripts/profile_cpu_replay.py pasture-test.mp4 --threads 2 --repeats 3
```

## IEEE publication assessment

**Scope fit is credible. Submission readiness is currently low.** IEEE Access publishes original applied engineering work, including new experiments and measurement methods. Its acceptance criteria require an original contribution, technically sound experiments, relevant prior work, and conclusions supported by data. The current upload demo and a live stream adapter would demonstrate engineering feasibility. A defensible submission needs the held-out continuous-video study and an ablation that shows when the adaptive method helps or fails at a matched CPU and false-alert budget. [IEEE Access scope](https://ieeeaccess.ieee.org/about/) · [Acceptance requirements](https://ieeeaccess.ieee.org/authors/preparing-your-article/)

The paper has a plausible contribution if it delivers **a specified, reproducible CPU scheduling method plus independent evidence about night-event detection, alert quality, and runtime cost**. A transparent negative result can support an applied paper if the evaluation adds useful knowledge and meets the journal's standards. Acceptance depends on the reviewers and the completed evidence. Reserve claims about crop-loss reduction, all-camera compatibility, and unaided webcam performance in darkness for studies that directly measure those outcomes.

## Review scope and search record

Focused literature and technical scoping review completed 9 December 2026. I read the supplied base paper and checked its DOI and publisher record. For the broader review I prioritized original peer-reviewed studies, source dataset documentation, official standards, and vendor documentation for product behavior. Recent preprints are identified as such. Search coverage emphasized 2021–2026, with earlier studies retained where foundational. The discovery below maps the evidence relevant to the proposal. It is a scoped review with no exhaustive screening count or pooled effect estimate.

| Search surface | Search subjects used |
|---|---|
| IEEE Xplore and publisher DOI records | Exact base title and DOI, `crop protection ungulates embedded edge AI YOLO`, `wildlife camera trap generalization` |
| Publisher and institutional paper collections | `real-time wildlife camera alert field deployment`, `nocturnal infrared wildlife detection motion history`, `two-stage wildlife edge event classification` |
| arXiv and academic literature discovery | `night IR crop damaging wildlife dataset`, `SAHI small object detection`, `ByteTrack`, `camera held-out WILDS` |
| Dataset and standards documentation | `Caltech Camera Traps`, `Snapshot Serengeti box labels`, `ExDark classes`, `ONVIF Profile T H.264 H.265` |
| Deployment documentation | `Frigate camera detect fps`, `ONNX Runtime static quantization CPU`, `OpenCV VideoCapture backend timeout`, `FFmpeg RTSP` |
