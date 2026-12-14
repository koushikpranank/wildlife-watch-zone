# Wildlife Watch Zone

Wildlife Watch Zone is a CPU-only, local computer vision app for monitoring a
webcam, an authorized RTSP feed, or a recording. Draw a virtual fence to track
people and supported animals, then review local alerts and annotated evidence.
The app also supports uploaded photos and offline video analysis.

Start with [How Wildlife Watch Zone works](docs/HOW_IT_WORKS.md) for a plain-English
walkthrough, architecture and flow diagrams, and how each technology is used.
The [project guide](docs/PROJECT_GUIDE.md) covers the change history and benchmark results.
The [day, infrared, and CCTV guide](docs/NIGHT_AND_CCTV_VALIDATION.md) covers
public test footage, drawing a fence, RTSP setup, and validation results.
Use the [operations guide](docs/OPERATIONS.md) for CPU tuning, headless feeds,
and optional alert delivery.
Use the [explainable surveillance guide](docs/EXPLAINABLE_SURVEILLANCE.md) to
launch the React dashboard, inspect decision evidence, and reproduce the
small-animal and infrared tests.
The [fresh night and cattle validation](docs/FRESH_NIGHT_CATTLE_VALIDATION.md)
compares the fine-tuned 832 candidate with the current CPU model.
The [compressed infrared replay](docs/COMPRESSED_IR_REPLAY.md) records the
recovered bear exit, cattle controls, and the CPU and memory comparison.
The [footage collection and labeling guide](docs/DATA_COLLECTION_AND_LABELING.md)
sets out the multi-site test data needed before a candidate can be promoted.

## How monitoring works

1. YOLOv8 detects people and animals. The app groups the raw labels into people,
   livestock, wildlife, and unknown objects.
2. The blue watch zone checks the bottom center of each detection box. In live
   mode and offline recording review, the separate mint fence tracks the
   selected groups. It can use a person's body center for close-up views.
3. A photo uses one observation. Video uses repeated observations for animals,
   with a default of three qualifying sampled frames out of the last five. The
   category also needs to be visible in the current sample. A person at or above
   the threshold is flagged immediately in the blue watch zone.
4. Wildlife and a person in the same zone produce a combined review flag.
   Contiguous wildlife observations in video form one event with the first and
   last sampled timestamps. The optional fence tracker can log an animal
   exit, a person confirmed inside, or a person crossing out.

The app can distinguish the labels supported by its pretrained model and class
map. The current wildlife group recognizes elephant, bear, zebra, and giraffe.
Classes such as wild boar, nilgai, and deer require other labeled data and suitable
weights.

## Run locally

Use Python 3.11 or 3.12. Run these commands from the repository root on macOS or Linux.

### React dashboard

Use an existing dynamic YOLO ONNX export. See the [export and setup guide](docs/EXPLAINABLE_SURVEILLANCE.md#start-the-react-dashboard)
for model preparation and Windows commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
npm ci --prefix frontend
npm run build --prefix frontend
WATCH_ZONE_WEIGHTS=/absolute/path/to/yolov8n.onnx \
  python -m uvicorn app.dashboard_api:app --host 127.0.0.1 --port 8000
```

Open [the local dashboard](http://127.0.0.1:8000).

### Windows PowerShell setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
npm ci --prefix frontend
npm run build --prefix frontend
$env:WATCH_ZONE_WEIGHTS = "C:\models\yolov8n.onnx"
.\.venv\Scripts\python.exe -m uvicorn app.dashboard_api:app --host 127.0.0.1 --port 8000
```

The first run downloads the pretrained `yolov8n.pt` file. With the weights already
available, the dashboard can analyze locally stored media offline.

### Live setup

1. In **Live monitor**, choose the host webcam, an authorized CCTV / RTSP URL, or a recording replay. The computer running the local API must be able to access the selected camera.
2. Set the rectangular watch zone for presence alerts. Use the fence editor to draw a polygon when you need track-based crossing or exit alerts. Keep the animal visible on both sides of the fence.
3. Select the CPU profile and optional detail scan, then start the feed. The preview shows detection boxes and track IDs; the track list summarizes people, livestock, and wildlife currently being followed.
4. Select any point on the decision timeline to inspect its plain-language reason, boxes, confidence scores, track position, and applied rule. Confirmed alerts also save a JPEG and CSV entry. The complete frame-by-frame record is downloadable as JSON Lines under `outputs/watch-zone/live/<run>/`.

A watch-zone presence alert reports an animal in an area. A fence alert requires a tracked subject first observed inside and then crossing outside. If a track disappears without an observed crossing, the system does not claim an exit. The dashboard manages one live feed per server process; the worker continues independently of browser refreshes. Keep the server bound to localhost for personal use and keep RTSP credentials private.

### Run from a terminal

```bash
python -B tests/test_offline.py
python -m unittest discover -s tests
python scripts/run_image.py photo.jpg
python scripts/run_video.py recording.mp4 30
python scripts/run_live.py --webcam 0
python scripts/run_live.py --replay recording.mp4
python scripts/run_live.py --replay recording.mp4 --profile "Low power"
python scripts/run_live.py --rtsp-env WATCH_ZONE_RTSP_URL
```

Set default thresholds in `config.yaml`, or use the live controls in the React dashboard. The default watch zone covers the full frame. The activity CSV is
`outputs/watch-zone/activity.csv`. The command-line tools also write their
annotated media to `outputs/watch-zone/`.

| Setting | Default |
|---|---|
| Photo processing size | 1728 px for photos with at least 1728 source pixels on the longest side |
| Video and smaller photo processing size | 640 px |
| Score required for a watch-zone status | 0.60 |
| Animal confirmation | 3 of the last 5 sampled frames, including current visibility |
| Video sampling target | 5 frames per second |
| Live full-frame model input | 416 px, CPU |
| Live extra zone processing | Adaptive, at most two crop passes per second |

### Lower-memory CPU installation

In a development environment with Ultralytics and the `onnx` package, export
the model once with `yolo export model=yolov8n.pt format=onnx dynamic=True imgsz=416 nms=False`.
Copy the export to the device. Then use a fresh Python environment:

```bash
pip install -r requirements-low-power.txt
export WATCH_ZONE_WEIGHTS=/absolute/path/to/yolov8n.onnx
uvicorn app.dashboard_api:app --host 127.0.0.1 --port 8000
```

An optional checkpoint supplied through `WATCH_ZONE_NIGHT_WEIGHTS` enables
the rate-limited night review pass. The tested MegaDetector `.pt` checkpoint
requires the regular PyTorch installation. Its output is a possible animal
for review. Only the existing species-based path can issue a wildlife alert.

[Marked detail and low-power benchmark](docs/MARKED_DETAIL_REPORT.md)

### Virtual fence alerts

In **Live monitor** or recording review, load a reference frame in the fence editor and draw a polygon around the boundary. You can edit points, undo or clear the shape, or enter coordinates as image percentages. A fence is separate from the rectangular watch zone: the zone reports presence, while the fence tracker follows individual IDs and confirms movement across the boundary.

Select people, livestock, or wildlife for tracking. Keep the subject's anchor point and both sides of the boundary visible. Review the track ID and timeline before relying on alerts; short, low-quality, or heavily occluded footage can break a track.

[Boundary and model comparison](docs/BOUNDARY_MODEL_REPORT.md)

To benchmark complete public crossing recordings on a CPU-only Windows PC
or Raspberry Pi, use the headless requirements and the
[full-recording crossing study](docs/CROSSING_STUDY.md).
The [operations guide](docs/OPERATIONS.md) covers grid detail scans, custom
detectors, adaptive exits, concurrent headless feeds, sustained-load testing,
and optional external alerts.

## Fine-tune on your own footage

Start with annotated photos or recordings from several camera positions. Label
each animal and person you expect the app to report. Include small animals,
partial occlusion, varied lighting, and empty scenes. Keep all frames from a
recording session together when splitting train, validation, and test data.

Export in YOLO detection format with matching filenames in `images/train` and
`labels/train`, and the same pattern for `val` and `test`. In the project root
create a `wildlife.yaml` with the same class order as the label exporter.

```yaml
path: /absolute/path/to/wildlife-dataset
train: images/train
val: images/val
test: images/test
names: [person, cow, sheep, elephant, bear, zebra, giraffe, wild_boar]
```

```bash
yolo detect train data=wildlife.yaml model=yolov8s.pt imgsz=960 epochs=50 project=runs/detect name=wildlife
yolo detect val data=wildlife.yaml model=yolov8s.pt split=test imgsz=960
yolo detect val data=wildlife.yaml model=runs/detect/wildlife/weights/best.pt split=test imgsz=960
```

If the new weights improve held-out performance, set `detector.weights` to the
`best.pt` path printed by the training run and update `class_map` with the exact
labels the model outputs.

The [implementation guide](docs/IMPLEMENTATION.md) maps requirements to the
pipeline, source files, tests, and validation limits. The
[live video research plan](LIVE_VIDEO_RESEARCH_PLAN.md) describes the night
data collection and IEEE evaluation. The
[public-data pilot](docs/PUBLIC_DATA_PILOT.md) explains why the project uses
COCO weights until target-camera data support a stronger detector. The
[field benchmark](docs/FIELD_BENCHMARK_REPORT.md) records day and infrared
replay results, failure examples, source footage, and measured CPU trade-offs.

For changes, see the [contribution guide](CONTRIBUTING.md). Generated media,
evidence, datasets, weights, and credentials are kept outside version control.

## Research manuscript

The [Wildlife Watch Zone manuscript source](docs/paper/README.md) describes the
camera pipeline, virtual-fence rules, and CPU replay results in the supplied
two-column IEEE Access format. It includes benchmark manifests and credited
example frames.

## Review crossings and measure camera performance

The [camera review workflow](docs/CAMERA_REVIEW_WORKFLOW.md) explains how to prepare
reference labels, review missed exits and unmatched alerts, compare tracking and
scan modes, save a camera profile, and collect a Windows CPU and camera diagnostic.
