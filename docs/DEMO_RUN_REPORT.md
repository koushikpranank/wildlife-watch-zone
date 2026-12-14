# End-to-end demo and held-out evaluation

**Run date:** 11 December 2026

**Decision:** the existing COCO model remains active. The fine-tuned candidate was not promoted.

## What was run

I replayed the complete five-recording hand-labeled crossing set. It contains 132.96 seconds from Nairobi, Bulgaria, Peru and Oregon, including paired zebras, distant roe deer, an infrared Andean bear, a night badger scene, and an Oregon black bear. These source recordings were excluded from candidate training and checkpoint selection. The benchmark checks file hashes and frame counts before scoring.

I ran the same CPU, Low power configuration and adaptive fence-arming rule for:

- **COCO:** YOLOv8n, 416-pixel live input, 3 analyzed frames per second.
- **Combined candidate:** the same COCO detector plus the fine-tuned 832-pixel bear/deer specialist, scheduled adaptively.

I also rendered a full 64.2-second annotated recording from the held-out Oregon black-bear session using the active COCO detector. The video shows the virtual boundary, detection box, confidence, track ID, and decision banner. One labeled exit is shown; the benchmark trace records the alert and timing.

## Results

| Measure | COCO | COCO + candidate | What it means |
| --- | ---: | ---: | --- |
| Hand-labeled exits detected | 3/5 | 3/5 | The added specialist did not improve exit recall in this rerun. |
| Missed exits | 2 | 2 | Both configurations missed the distant deer and the infrared bear exit. |
| False exit alerts | 0 in 0.0369 camera-hours | 0 in 0.0369 camera-hours | The recording time is too short to estimate a field rate. |
| Identity switches | 2 | 2 | The tracked animal identity changed twice in this set. |
| Median alert delay | 0.16 s | 0.16 s | Measured from the labeled first outside time; replay only. |
| Matched labeled box samples | 145/209 | 150/206 | Candidate boxes matched slightly more samples overall, but the deer box result remains weak. |
| Mean CPU (one core) | 21.73% | 27.85% | The specialist added 6.12 percentage points on this replay. |
| Sampled peak worker RAM | 165.2 MiB | 227.7 MiB | The specialist used 62.5 MiB more peak memory. |
| Wildlife presence alerts | 6 | 8 | Includes events without a labeled exit; not a measure of exit accuracy. |

The candidate raised more wildlife presence alerts, but that did not translate to more correctly detected crossings. The extra box matches do not change the missed deer exit or weak deer box matching. This is a reason to keep COCO active while collecting better labeled data.

## Demo recording

- [Annotated full black-bear recording (WebM)](../outputs/demo-20261211/recording/black-bear_result.webm)
- [Frame at the crossing](../outputs/demo-20261211/recording/black-bear_crossing_frame.jpg)
- [Per-sample explanation trace (JSONL)](../outputs/demo-20261211/recording/black-bear_explanations.jsonl)
- [Live-replay alert log (CSV)](../outputs/demo-20261211/recording/live-alerts.csv)
- [Live-replay exit evidence image](../outputs/demo-20261211/recording/live-exit-evidence.jpg)
- [Machine-readable comparison and per-session results (JSON)](../outputs/demo-20261211/crossings/summary.json)
- [Reproducible demo configuration](../outputs/demo-20261211/coco-demo.yaml)

The black-bear clip is from Oregon and is published under CC BY-SA 2.0 by Kameron Perensovich: [original source](https://commons.wikimedia.org/wiki/File:Black_bear_-_trail_camera.webm). The video is a replay, not footage from a connected webcam or CCTV camera.

## End-to-end flow

```mermaid
flowchart LR
    A[Held-out video file] --> B[OpenCV decodes frames]
    B --> C[Sample 3 frames per second]
    C --> D[COCO YOLOv8n on CPU]
    D --> E[Animal boxes, class and confidence]
    E --> F[Temporal confirmation]
    F --> G[Boundary tracker assigns IDs and checks fence side]
    G --> H[Exit event and delay measurement]
    E --> I[Draw boxes and confidence]
    G --> I
    H --> J[CSV and JSON explanation trace]
    I --> K[Annotated WebM recording]
```

1. **Read the video:** OpenCV decodes the source frames and keeps their timestamps.
2. **Choose samples:** The low-power setting analyzes about three frames each second instead of every frame.
3. **Find animals:** The COCO YOLOv8n model runs on the CPU and returns object boxes, labels and confidence scores.
4. **Confirm detections:** The project applies its score and recent-frame rules to reduce one-frame noise.
5. **Track each animal:** The boundary tracker associates detections over time, assigns a track ID and checks the configured fence polygon.
6. **Create an alert:** A qualified movement across the fence creates an exit event with the track ID and source timestamp.
7. **Save evidence:** The offline renderer draws boxes, labels, fence and status into the WebM. A JSONL trace stores per-sample reasoning. The live replay worker separately writes exit alerts and JPEG evidence to CSV/JPEG files.
8. **Score the run:** The benchmark compares predicted tracks and alerts with the hand-labeled boxes and exit times, then measures CPU and peak worker RAM.

The video and JSONL trace were generated by the offline video pipeline. The separate alert CSV and evidence image came from replaying the same session through the live tracking worker. The demo is not a live CCTV-network test.

## Model and data

- **Active model:** general-purpose COCO-pretrained YOLOv8n. The project remains on its COCO profile; this CPU replay used the local ONNX export of YOLOv8n. Its built-in classes include common animals such as bear, zebra, elephant and giraffe, but not every local wildlife species.
- **Candidate:** a fine-tuned bear/deer model used only as a second detector in the comparison. Training sources, split design and settings are documented in [the night model pilot report](NIGHT_MODEL_PILOT.md) and [the fresh night/cattle report](FRESH_NIGHT_CATTLE_VALIDATION.md).
- **Held-out evaluation:** complete recordings are labeled with boxes, persistent animal IDs, fence polygons and exit times. They were not used to train or select the candidate checkpoint. The five-session set is still small and covers only a few recording conditions.
- **Preprocessing:** videos are replayed at their original timing and analyzed at the low-power sampling rate. The reference manifest fixes the expected duration, frame count and SHA-256 for each video. This prevents accidental evaluation on a changed or truncated copy.

This evaluation does **not** prove that the model is free of overfitting or works with any camera. It shows transfer to a small held-out set. The missed deer and bear exits and weak deer boxes show that species, distance, night lighting, resolution, blur and camera angle still affect performance.

## What to improve next

1. Collect several complete sessions from new fixed cameras, including long empty periods, livestock, night/IR, distant animals, overlap and occlusion.
2. Hand-label each animal's box and persistent ID through the clip, note hidden intervals, and mark the first time it is outside the fence.
3. Hold out whole camera sites. Do not put neighboring frames from one recording into both training and test splits.
4. Train and compare on those site-separated labels. Inspect missed boxes and identity changes, not just image-level presence scores.
5. Run 15–60 minute empty and mixed-video tests on the actual old Windows PC. Record CPU model, RAM, Windows version, input resolution, analyzed FPS, frame drops, false alerts per camera-hour, alert delay and peak memory.
6. Keep COCO active until the candidate improves held-out crossing results and remains within the target PC's resource budget.

## Reproduce

From the repository root, with the existing CPU environment installed:

```bash
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json outputs/crossing-study/media \
  --model current=outputs/marked-detail/models/yolov8n.onnx \
  --night-specialist outputs/night-model-pilot/training-hard-negatives-v2/candidate/weights/best.onnx \
  --specialist-size 832 --specialist-policy adaptive \
  --variant baseline --variant combined --boundary-arming adaptive --zone-alerts \
  --output outputs/demo-20261211/crossings

python scripts/run_video.py outputs/crossing-study/media/black-bear.mp4 \
  --config outputs/demo-20261211/coco-demo.yaml \
  --out outputs/demo-20261211/recording
```

The results in this report were collected on an Apple M4 Pro with 24 GB RAM. They are not measurements from the intended old Windows PC.
