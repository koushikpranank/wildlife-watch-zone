# Day, infrared, and CCTV validation

## Draw and test a virtual fence

1. In **Monitor**, choose **Replay recording**, **Webcam**, or **CCTV (RTSP)**. Keep both sides of the intended fence visible. For a ground boundary, keep the ground in frame.
2. Select **Draw fence** next to **Camera preview**, then **Load reference frame**. Click around the area in order or drag the numbered corners. Click **Save fence**.
3. For automatic alignment, open **Suggest alignment from image edges**, choose a side near a visible rail or ground edge, and click **Suggest edge**. Review the mint suggestion against the gray current outline. Click **Use suggested outline** to apply it. Repeat for other sides as needed.
4. Under **Fence & alerts → Track inside the fence**, select the groups to monitor, then start the feed. Stop the feed before moving the fence or changing settings. **Fence options → Fence input → Enter coordinates** accepts known polygons.
5. Test a crossing and check **Recent alerts**, the track number, and the saved evidence. The blue watch zone and mint fence have separate alert rules.

The alignment aid searches near the marked side for a sufficiently long, similarly oriented line. Shadows, crop rows, and buildings can also create lines. Curved, obscured, or low-contrast edges can require manual placement. Inference runs on the original camera frames, and edge alignment runs only when requested during setup.

## Person fence test

A staged eight-second replay moved a cropped person from the Ultralytics
sample image through a polygon. The 416 px YOLOv8n ONNX detector analyzed the
recording at five samples per second with **Body center** selected. The worker
logged `PERSON IN FENCE` at 0.20 s and `PERSON EXIT` at 4.85 s for the same
track. Chromium also showed both alerts through the Monitor. This was a
controlled software test. Run a real walk-through to check your camera angle,
lighting, and detection settings. [Ultralytics sample image](https://ultralytics.com/images/bus.jpg)

On a close-up webcam, keep your torso visible and watch for the green marker.
When it remains inside the mint outline for two qualifying samples, the app
logs that person inside. Walk outside the outline while staying in frame to
test the exit. [Person alert configuration](OPERATIONS.md#person-fence-alerts)

## How the night pipeline works

The main YOLOv8n detector still checks each sampled frame. With **Night animal review** enabled, MegaDetector Compact can make a second pass when the primary detector has no high-confidence animal in the watch zone and the frame-time budget allows it. **Auto (dark view)** also checks average brightness. **Infrared camera** allows a review on bright IR frames. The second pass is limited to one attempt every two seconds by default.

Violet markers or boxes show possible animals for review. Species-specific detections drive the main alerts and the tracker's exit decisions. A very dark or low-contrast view can break an existing track and generate a separate **DEGRADED VIEW** notice.

Select the installed checkpoint under **Night vision → Night animal review**. You can also set `WATCH_ZONE_NIGHT_WEIGHTS` before starting the app or set `live.night_review_weights` in the config. [MegaDetector](https://github.com/microsoft/MegaDetector) · [Compact checkpoint](https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1)

Download the compact checkpoint separately and store it outside version
control. Use the PyTorch installation for this `.pt` file.

## Recorded results

The standard and low-quality comparisons used 416 px YOLOv8n, 5 analyses per second, and the same confidence rules. The low-quality inputs were made from the same recordings at 480×270, 25 fps, and H.264 CRF 38. File bitrates were approximately 31–41 kb/s. These short replays isolate the effect of resolution and heavy compression.

| Clip | Standard replay | Low-quality replay | What the night review recovered |
| --- | --- | --- | --- |
| Daytime zebra | Wildlife alert at 0.40 s | Wildlife alert at 0.40 s | — |
| Daytime cattle | Zero wildlife alerts | Zero wildlife alerts | — |
| Peru infrared bear | Wildlife alert at 4.00 s | Zero wildlife alerts | Possible animal at 2.00 s and 4.00 s at 3 analyses/s |
| Ecuador infrared bear | Zero wildlife alerts | — | Possible animal in four checks |
| Infrared fox | Zero wildlife alerts | — | Possible animal in four checks |
| Infrared jackal | Degraded-view notice only | — | Possible animal in four checks, and a degraded-view notice |

With a manually labeled boundary and adaptive arming, the preview recordings show two zebra exits at 4.88 s and the Peru bear exit at 4.44 s. The local MP4s preserve the preview timing and add the alert text from the saved log. [Crossing references](examples/crossing-study/references.json)

The adaptive YOLOv8n ONNX replay rerun detected **4/5** exits in 132.96 seconds,
with **zero unmatched alarms**, **three identity switches**, and **0.34 s median
alert delay** from the labeled exits. It missed the distant roe deer. The
PyTorch replay confirmed the same four exits with a 0.26 s median alert delay.

To repeat the dashboard tests, download the source clips listed below. The
benchmark commands generate local artifacts under `outputs/`, which is
excluded from Git.

The matched 3 fps and 5 fps runs on six standard clips averaged **34.3% and 45.6% of one CPU core**, respectively, on the Apple Silicon test Mac. Both rates missed the Ecuador bear, fox, and jackal as confirmed wildlife. At 3 fps with night review, the four night replay cases took **29–39% of one core**, sampled **551–589 MiB RSS**, and had **97–105 ms p95** from frame receipt to result. The replays reported zero selected-frame discards. These measurements cover the worker, and exclude network transport delay and browser rendering.

A lower camera bitrate can remove detail the model needs. Start with **Low power** at 416 px and 3 analyses/s for a slow machine, then increase the rate if brief exits are missed. Keep the low-power preview at two updates per second while measuring the device. In **Detection and overlay**, enable **Higher preview refresh** for up to five updates per second when the machine has room. The preview refresh and the detection rate can be adjusted separately within that limit.

Reproduce the low-quality Peru review after preparing the original clip as
described in the [field benchmark](FIELD_BENCHMARK_REPORT.md#reproduce-the-benchmark).

```bash
ffmpeg -i ir-bear-peru.mp4 -vf scale=480:-2 -c:v libx264 -crf 38 -an ir-bear-peru-low.mp4
python scripts/compare_live_profiles.py ir-bear-peru-low.mp4 --profile "Low power" \
  --weights yolov8n.pt --night-mode infrared --night-weights MDV6-yolov10-c.pt \
  --output outputs/night-compare/ir-bear-peru-low.json
```

## Connect a CCTV feed

Use the RTSP URL supplied by the camera or recorder, often with a separate H.264 substream. Check playback in VLC using **Open Network Stream**, then enter the same address under **Monitor → CCTV (RTSP)**. The input is masked. Keep credentials local and use a camera or recorder you are authorized to monitor.

For a reproducible test without a camera, start MediaMTX on the test machine and publish a known clip at its original pace. Use an H.264 test clip, such as the prepared zebra or infrared recording. Start with a loopback-only RTSP server for this test. [MediaMTX publishing documentation](https://mediamtx.org/docs/publish/ffmpeg)

```yaml
rtspAddress: 127.0.0.1:8554
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
paths:
  test:
    source: publisher
```

```bash
mediamtx loopback.yml
# In a second terminal
ffmpeg -re -stream_loop -1 -i CLIP.mp4 -map 0:v:0 -c:v copy -an \
  -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/test
```

Paste `rtsp://127.0.0.1:8554/test` into the monitor. After seeing a live preview, stop the publisher and verify that the monitor reports the outage. Restart the publisher and check that frame analysis resumes. In the local acceptance run, the worker logged a daytime wildlife alert and an outage, then resumed analysis and marked a possible animal in the compressed IR stream. The run used the same worker as the dashboard.

### Public test sources

| Source | How to use it |
| --- | --- |
| [Zebra at Nairobi National Park](https://commons.wikimedia.org/wiki/File:Zebra_at_Nairobi_National_Park.webm) | Download and replay a daytime wildlife alert and two fence exits. |
| [USDA cattle footage](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm) | Replay a crowded herd and check that it stays classified as livestock. |
| [Andean bear camera-trap dataset](https://zenodo.org/records/19964656) | Use the Peru and Ecuador files listed in the source manifest for the infrared cases. |
| [NESTLER wildlife video dataset](https://zenodo.org/records/17036940) | Use the marked fox and jackal recordings from the night-vision subset. |
| [Public Mux HLS demo](https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8) | Relay this H.264 playlist through FFmpeg to local RTSP. Omit `-stream_loop -1` for the playlist. It checks transport with animation. [HLS.js test setup](https://github.com/video-dev/hls.js/blob/master/demo/basic-usage.html) |
| [Cornell Lab FeederWatch Cam](https://www.allaboutbirds.org/cams/cornell-lab-feederwatch) | Public live camera for viewing. The webpage itself provides no RTSP input for the monitor. |

The 320×184 H.264 variant of the public Mux demo also passed through FFmpeg
and MediaMTX into the ONNX worker. Once frames arrived, the worker analyzed
60 frames in 20.2 seconds at a 3 fps target, with one selected-frame discard.
It averaged 12.1% of one CPU core and sampled a 283 MiB RSS peak. This is a
transport and CPU check on animation. The wildlife results are in the table
above.

Exact filenames, credits, licenses, and audit timestamps are in the [source manifest](examples/field-benchmark/sources.json). Keep the locally annotated bear videos for private evaluation under the source license. For production readiness, repeat day and night tests with authorized site cameras, run 15–60 minutes on the intended hardware, and assess false alerts during labeled empty footage. [Soak instructions](OPERATIONS.md#sustained-load-tests)
