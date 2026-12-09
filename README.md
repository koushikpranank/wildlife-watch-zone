# Wildlife Watch Zone

Wildlife Watch Zone is a CPU-only, local computer vision app for monitoring a
webcam, an authorized CCTV feed, or a recorded replay. Mark a rectangle to
watch, then review detections, local alerts, and annotated evidence. The app
also supports uploaded photos and offline video analysis.

## How monitoring works

1. YOLOv8 detects people and animals. The app groups the raw labels into people,
   livestock, wildlife, and unknown objects.
2. The bottom center of an object's box determines whether it is inside the
   watch zone. The yellow marker shows that point on the annotated media, and
   the blue rectangle shows the watch zone.
3. A photo uses one observation. Video uses repeated observations for animals,
   with a default of three qualifying sampled frames out of the last five. The
   category also needs to be visible in the current sample. A person at or above
   the threshold is flagged immediately.
4. Wildlife and a person in the same zone produce a combined review flag.
   Contiguous wildlife observations in video form one event with the first and
   last sampled timestamps. This measures observed presence inside a rectangle.
   Tracking individual animals across a boundary is part of the research plan.

The app can distinguish the labels supported by its pretrained model and class
map. The current wildlife group recognizes elephant, bear, zebra, and giraffe.
Classes such as wild boar, nilgai, and deer require other labeled data and suitable
weights.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The first run downloads the pretrained `yolov8n.pt` file. With the weights already
available, the dashboard can analyze locally stored media offline.

### Live setup

1. Open **Monitor**. Select **Webcam** and index `0`, or select **CCTV (RTSP)**
   and enter the stream supplied by your camera or recorder. H.264 RTSP is the
   first CCTV target. A webcam connected to your computer is available when the
   Streamlit server runs on that computer and has permission to use it.
2. Set the blue watch zone using the sidebar. In **Feed setup**, optionally
   mark a violet detail area that gets extra analysis. For the Idaho cattle
   footage, use **Lower third** with overlapping tiles. The full frame remains
   under analysis, including the area outside the violet outline.
3. Choose **Low power** to analyze three frames per second and send a compact
   preview. Use **Overlay and alerts** to select boxes or markers, set the
   analysis rate, or change alert types. Start or restart the feed to apply
   settings. **Replay recording** accepts an upload or a local path.
4. Review the feed, process CPU and RAM, evidence, and alert CSV. Alerts and
   JPEG evidence are written locally under `outputs/watch-zone/live/<run>/`.

The dashboard manages one live session on the host. The worker is independent of
the dashboard refresh. Use **Stop** to release the feed. Keep the
dashboard bound to localhost for personal use. Keep stream credentials in the
dashboard's masked field or a local environment variable for the CLI.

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

Set the default rectangle and thresholds in `config.yaml`, or use the dashboard
sliders. The default watch zone covers the full frame. The activity CSV is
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
streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

An optional checkpoint supplied through `WATCH_ZONE_NIGHT_WEIGHTS` enables
the rate-limited night review pass. The tested MegaDetector `.pt` checkpoint
requires the regular PyTorch installation. Its output is a possible animal
for review. Only the existing species-based path can issue a wildlife alert.

[Marked detail and low-power benchmark](docs/MARKED_DETAIL_REPORT.md)

### Animal exit alerts

Open **Animal exit alerts** in **Feed setup**. Select the blue watch zone or
enter a custom polygon as one `x,y` percentage pair per line in order around
the region. Choose the groups to track and keep the camera and boundary fixed.
The first-frame edge guide shows strong outlines and the numbered boundary
vertices. An exit shows a banner and saves the animal's track ID, timestamp,
polygon, and image in the local alert log.

Keep enough ground visible on both sides. The worker confirms an animal inside
and then outside the boundary on successive observations. A track disappearing
from the video does not produce an exit. The marked detail area still controls
where extra image analysis runs.

[Boundary and model comparison](docs/BOUNDARY_MODEL_REPORT.md)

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
