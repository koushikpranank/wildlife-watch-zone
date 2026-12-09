# Boundary tracking and detector comparison

9 December 2026 · Wildlife Watch Zone · Local CPU deployment

## Boundary, image edges and alarm

The boundary is a virtual fence marked on the video. Its vertices are entered in order using percentages from the left and top of the frame. The edge guide uses Canny edge detection on a reduced reference frame to bring out silhouettes and strong lines. In the supplied cattle recording, it highlights cattle, trees, clouds and grass. A person places the boundary on the guide because the same edge detector also outlines objects unrelated to the boundary.

```mermaid
flowchart LR
    A[Camera frame] --> B[CPU detector and optional marked detail]
    B --> C[Match animals across frames]
    C --> D[Check bottom-center point against polygon]
    D --> E[Confirm observations inside and outside]
    E --> F[Exit banner and local alert evidence]
    A --> G[One-frame edge guide for setup]
```

The tracker uses the position and overlap of successive detections and a short motion estimate. A track must have two qualifying observations inside and then two outside. The margin on both sides defaults to 1.5% of the shorter image side. Low-score detections can help keep an existing track, and only qualifying observations count toward an exit. A brief miss cannot supply an outside observation. Lost tracks expire, and a degraded camera view or reconnect clears the current tracks. The track ID is local to one session. Heavy overlap, camera movement and poor visibility can still cause missed exits or identity switches.

The **Fence & alerts** panel supports a rectangular watch zone or a custom polygon. It shows which animals are inside, near the boundary, or outside, with session track IDs beside their markers. An exit produces an on-screen alert, a CSV record, and saved frame evidence. Keep visible ground on both sides so there are enough outside observations. Use the separate violet detail area to allocate more pixels to distant animals.

### Replay checks

| Check | Observed result |
| --- | --- |
| Supplied 19-second cattle clip, with a marked pasture boundary | No exit events in the replay. The 9.5-second review image shows the cattle and the proposed boundary. |
| Public zebra clip, with the east side of the demonstration boundary at 55% of the frame | One observed exit, zebra #2, at 4.72 s into the recording. The other zebra stayed inside at the alert frame. |
| Automated synthetic replays | Confirmed an exit with evidence and a track ID. Tested boundary jitter, an already-outside animal, low-confidence sightings, and loss of a track. |

The zebra boundary was selected for a visible crossing demonstration. This clip checks the pipeline and gives no estimate of field alarm accuracy. The timestamp is confirmation time in the recording. [Zebra footage](https://commons.wikimedia.org/wiki/File:Zebra_at_Nairobi_National_Park.webm) · [USDA cattle footage](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm)

## Model training and comparison

I compared COCO-pretrained YOLOv8n and YOLO11n with two YOLO11n fine-tuning runs. Both runs used Open Images box annotations for cattle, sheep and people. The first used 60 training photos for 12 epochs with the first eight layers frozen. The expanded run used 124 training photos for 18 epochs with the first four layers frozen. Each used 512 px training images, AdamW, a batch of eight and seed 42. The same 24 photos selected model checkpoints through validation. The same 36 test photos contain 35 cattle boxes, and I used the same score threshold of 0.60 and 0.50 box overlap for each fixed-threshold comparison. The supplied video and zebra replay were kept outside the training set. [Open Images data](https://storage.googleapis.com/openimages/web/download_v7.html) · [YOLO11 architecture and official checkpoint](https://docs.ultralytics.com/models/yolo11/)

The labeled cattle frames are the three frames from the [marked detail benchmark](MARKED_DETAIL_REPORT.md). Each detector received the same 416 px overview and one 512 px tile. The replay CPU and RAM figures include the detector, decoder, optional detail pass, tracker, overlay, and local logging in an isolated process on Apple M4 Pro. The video was the original 1080p AV1 file. The numbers are short single-run measurements. Sustained low-power hardware performance still needs a device test.

| Model | Cattle matched in video frames | Cattle matched in held-out photos | Cattle AP50 in held-out photos | Replay CPU, one core | Peak sampled RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **YOLOv8n COCO** | **24/39** | 16/35 | **61.7%** | 47.6% | 413 MiB |
| YOLO11n COCO | 18/39 | **18/35** | 61.2% | 47.9% | 438 MiB |
| YOLO11n, first fine-tuning run | 1/39 | 13/35 | 43.8% | 47.5% | 403 MiB |
| YOLO11n, expanded fine-tuning run | 17/39 | 13/35 | 51.6% | 48.8% | 447 MiB |

AP50 summarizes the precision and recall trade-off across confidence thresholds with 0.50 box overlap. The match columns use the operational score threshold of 0.60. The video boxes describe the selected hand-labeled subset, so the table does not estimate full-video precision. YOLOv8n with ONNX and marked detail remains the deployment choice for this footage. It recovered the most labeled cattle in the video and retained coverage of wildlife classes. The three-class fine-tuned models would also lose the COCO wildlife labels if used as the primary detector. [Recorded measurements](examples/boundary-models/measurements.json)

The four smallest selected cattle boxes each covered less than 0.4% of the source frame. None of the four matched in the main comparison. A targeted crop of the far-left corner recovered one of those four and reduced overall matches from 24 to 20 on the same frames. This is a targeted diagnostic on the supplied clip. If a boundary depends on such small animals, collect footage with better pixel coverage there and label those examples specifically.

## Repeat the setup

For the zebra demonstration, choose **Fence & alerts → Custom fence** and select **Wildlife** under **Track inside the fence**. In **Fence options**, choose **Enter coordinates** and use the following vertices:

```text
30,42
55,42
55,79
30,79
```

Create an image-based edge guide and marker map:

```bash
python scripts/inspect_boundary.py /path/to/cattle.webm --seconds 9.5 --weights /path/to/yolov8n.onnx \
  --vertex 6 64 --vertex 96 64 --vertex 96 97 --vertex 6 97 --output outputs/boundary-models/cattle-visual
```

Train with a CUDA GPU on a training machine and export the resulting lightweight model for CPU use. Set the dataset file to independent train, validation, and test locations. The pilot used CPU training on this host.

```bash
pip install -r requirements.txt onnx
python scripts/train_cpu_candidate.py /path/to/data.yaml --model yolo11n.pt \
  --device 0 --imgsz 640 --batch 16 --workers 4 --epochs 50 --output runs/boundary-training
```

The candidate is exported with dynamic input sizes and raw detections. To evaluate it in the same CPU worker, set `WATCH_ZONE_WEIGHTS` to the exported ONNX file and repeat the same clips and operating profile. [Training script](../scripts/train_cpu_candidate.py) · [Replay and comparison script](../scripts/compare_live_profiles.py)

## Next accuracy test

Record actual animals crossing a fixed boundary, with both sides visible. Include brief occlusion, two animals crossing together, distant subjects, infrared, motion blur and empty scenes. Label track IDs and the first exit time by hand. Evaluate complete camera sessions from unseen sites, then measure missed exits, false alarms per camera-hour, identity switches, and alert delay on the intended device. A detector that improves a still-image score can still lose tracks in video. Use the crossing results to choose the final model.
