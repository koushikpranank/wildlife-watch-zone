# Marked detail and low-power benchmark

9 December 2026 · Wildlife Watch Zone · CPU-only

The marked detail pass recovered **24 of 39** manually selected cattle across three frames, compared with **17 of 39** for the 416 px baseline. At 9.5 seconds, near the supplied screenshot, it matched **8 of 13** selected cattle compared with **6 of 13**. The low-power ONNX profile with detail used **48.7% of one logical CPU core** and **444 MiB** of peak sampled process RAM in the 19-second replay.

## What changed

The blue rectangle controls which animals can trigger an alert. The violet rectangle marks an area to inspect in more detail. On the cattle clip, the lower third contains the herd. The worker still analyzes the full image and can take one higher-detail look at the marked strip. With two overlapping tiles selected, it alternates between the left and right portions. It projects boxes back to their original locations and merges overlapping boxes for the same class. Each extra pass is capped in rate and fitted to the estimated frame budget. The detail pass ran on 28 of 58 analyzed frames in the supplied AV1 replay.

The dashboard draws compact ground-position markers at the current confidence threshold. **Boxes** under **Detection and overlay** shows individual predictions and scores. The live counter reports cattle detections in the displayed watch-zone frame and may rise or fall between frames. Counting unique cattle across time would require tracking or manual review.

```mermaid
flowchart LR
    A[Camera or recorded file] --> B[Newest frame buffer]
    B --> C[Full-frame YOLOv8n]
    C --> D[Optional marked detail crop]
    D --> E[Merge animal boxes]
    E --> F[Watch-zone confirmation and alerts]
    E --> H[Preview markers or boxes]
    C --> G[Rate-limited night animal check]
    G --> H
```

## Supplied cattle video

The supplied original is a 19.17-second 1920×1080 AV1 recording at 30 fps. For the frame audit I selected and drew reference boxes around 39 individually distinguishable cattle at 3.0, 9.5, and 15.5 seconds. Several distant or overlapping animals are visible beyond the scored subset. A detection was matched once when it had the cow label, a score of at least 0.60, and at least 0.50 intersection-over-union with a manually drawn box. The same references were used for every variant. The two-tile audit alternated which tile ran on each frame. Live replay can show either tile or the overview alone at a given instant. [USDA original video](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm) · [Manual reference boxes](examples/marked-detail/cattle-reference.json) · [Individual frame results](examples/marked-detail/frame-audit.json)

| Detection setup | 3.0 s | 9.5 s | 15.5 s | Matches |
|---|---:|---:|---:|---:|
| Original YOLOv8n, PyTorch, full frame 416 px | 3/11 | 6/13 | 8/15 | 17/39 |
| Same weights, ONNX, full frame 416 px | 3/11 | 6/13 | 8/15 | 17/39 |
| ONNX, full frame 640 px | 8/11 | 6/13 | 9/15 | 23/39 |
| ONNX, 416 px plus the whole marked strip at 512 px | 7/11 | 7/13 | 8/15 | 22/39 |
| **ONNX, 416 px plus one 512 px tile of the marked strip** | **7/11** | **8/13** | **9/15** | **24/39** |

The improvement is **7 additional matches out of the same 39 references**, or 17.9 percentage points on this selected subset. Fifteen references remained unmatched in the best setting. Full-frame 640 px came within one match and had lower measured CPU than the marked variant in this run. A marked pass is useful when the area that needs detail is known in advance. Compare both variants on a new scene before selecting one for general use.

## CPU and memory

I replayed the entire original in isolated processes on an Apple M4 Pro. The baseline uses the original 416 px / 5 fps analysis settings on the current worker. The low-power preset uses 416 px / 3 fps, constrains FFmpeg decoder threads for compatible file or RTSP sources, and encodes a preview up to 640 px at 2 fps. It keeps the original input pixels for inference. Preview scaling happens before drawing. The app retains the latest frame and preview and writes alert evidence to disk. A local recording path avoids holding an uploaded video in browser-server memory.

| Paced worker setup | CPU, one logical core | Peak sampled RAM | p95 frame-to-result |
|---|---:|---:|---:|
| PyTorch, baseline | 62.7% | 723 MiB | 71 ms |
| PyTorch, Low power | 54.8% | 674 MiB | 74 ms |
| ONNX, Low power | 48.0% | 459 MiB | 67 ms |
| ONNX, Low power, full frame at 640 px | 46.9% | 488 MiB | 76 ms |
| **ONNX, Low power, marked tiles** | **48.7%** | **444 MiB** | **78 ms** |
| ONNX, Low power, marked tiles, H.264 copy | 43.2% | 371 MiB | 79 ms |

With the supplied AV1 input, ONNX plus marked tiles used **22% less CPU and 39% less peak RAM** than the baseline. The H.264 row is a 1080p/30 re-encode of the same recording and illustrates the effect of changing the incoming codec. That row measures resources only. CPU equals worker process time divided by paced wall time after warm-up. RAM is total worker resident memory sampled every 40 ms. The figures cover the decoder, model, annotation and logs. The browser, network, device power draw, and sustained thermal behaviour were outside this benchmark. Each row is a single short run, so small CPU differences should be repeated. [Raw replay results](examples/marked-detail/replay-results.json)

## Infrared animal review

The optional second pass runs when average watch-zone brightness is low and the main model has no qualifying wildlife or livestock detection in the zone. It runs at most once every two seconds, shares the frame budget with detail processing, and marks a possible animal for review. Its generic animal detections are separate from confirmed wildlife alerts.

| Infrared clip | Possible animal found | Review checks | Primary-only CPU | With review CPU | Extra peak RAM |
|---|---:|---:|---:|---:|---:|
| Ecuador bear | Yes | 5 | 29.2% | 34.7% | 71 MiB |
| Fox | Yes | 5 | 35.0% | 40.4% | 94 MiB |
| Jackal | Yes | 8 | 37.7% | 41.7% | 86 MiB |

These runs used PyTorch for both YOLOv8n and MegaDetector Compact. Each row is a single pass. The jackal clip still produced a degraded-view alert. The secondary checks offered review candidates while the existing species-based path produced no wildlife alerts. This design can miss short visits between checks or skip an animal already mislabeled with a high-confidence livestock label. Test longer recordings with empty IR scenes and livestock before enabling the second model continuously. [IR bear data](https://zenodo.org/records/19964656) · [Fox and jackal data](https://zenodo.org/records/17036940) · [MegaDetector](https://github.com/microsoft/MegaDetector)

## Reproduce or extend the comparison

Export a dynamic YOLOv8 detection graph with raw outputs. Keeping the detection head and trained weights the same lets the benchmark isolate the runtime and crop changes. The smaller installation uses ONNX Runtime with OpenCV and can run the dashboard without PyTorch. [Ultralytics export guide](https://docs.ultralytics.com/modes/export/)

```bash
yolo export model=yolov8n.pt format=onnx dynamic=True imgsz=416 nms=False
python scripts/compare_live_profiles.py /path/to/cattle.webm --weights yolov8n.pt \
  --output outputs/marked-detail/baseline.json
python scripts/compare_live_profiles.py /path/to/cattle.webm --weights yolov8n.onnx \
  --profile "Low power" --detail-area 0 0.67 1 0.96 --tiles 2 \
  --output outputs/marked-detail/onnx-marked.json
```

Use `--references docs/examples/marked-detail/cattle-reference.json` to score the same still frames, or `--full-size 640` without `--detail-area` to compare the higher-resolution overview. Test night review in the regular development environment with `--night-weights /path/to/MDV6-yolov10-c.pt`. The supplied AV1 file has SHA-256 `4cd8d6b2f192ddeaae4e9a26e68f4f78dae5750ea72df060405ce975e237684b`. [Analysis script](../scripts/compare_live_profiles.py)

The dashboard was checked in Chromium at desktop and phone widths. It played the original recording, displayed the live markers and resource readings, and offered a restart when the replay ended. A separate local H.264 RTSP fixture verified an offline alert, a wildlife alert, and recovery after a publisher disconnect. The fixture uses replayed footage over localhost.

## Next research run

1. Label day, visible-light night, and infrared recordings from the actual cameras. Include small animals, overlapping animals, empty nights, livestock, and the local wildlife classes missing from COCO. Keep entire camera sites separate for training, validation, and testing. Keep this cattle clip in the comparison set.
2. Fine-tune YOLOv8n on the training set. Compare that single model with the current full-frame and marked baselines, then with a compact night animal detector followed by a wildlife-versus-livestock classifier. Train and evaluate the classifier on actual difficult examples. Test blur and compression variation during training before switching weights.
3. On the intended low-power device and camera, measure sustained process CPU, RAM, power, and event response. Report missed events, false alerts per camera-hour, entry-to-alert delay, and box recall by size and lighting. Repeat runs with an identical feed and test whether the marked scan improves recall within the same CPU budget.

No custom training was performed on the supplied cattle clip. The fine-tuned model comparison requires independent labeled recordings. This benchmark validates a prototype and gives deployment candidates to test on physical low-end equipment.
