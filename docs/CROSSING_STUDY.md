# Full-recording crossing benchmark

The results below are public development pilots. The independent,
site-disjoint study and native Windows CCTV measurements are pending.

## Setup

YOLOv8n and YOLO11n used the same live tracker, 416 px input, CPU ONNX Runtime, and the **Low power** profile at 3 analyzed frames per second. Detail cropping and generic night review were disabled. All five recordings were decoded at normal playback speed on an Apple M4 Pro with 24 GB of RAM. The worker sampled the decoded frames at the configured rate.

| Full recording | Site in this project | Challenge | Duration |
| --- | --- | --- | ---: |
| [Nairobi zebras](https://commons.wikimedia.org/wiki/File:Zebra_at_Nairobi_National_Park.webm) | Previously reviewed | Two nearby exits | 8.44 s |
| [Vitosha roe deer](https://commons.wikimedia.org/wiki/File:Capreolus_capreolus-roe_deer-Bulgaria-female-4_VP8.webm) | New | Distant subject and fast motion | 9.96 s |
| [Andean bear, Peru](https://zenodo.org/records/19964656) | Previously reviewed | Infrared, blur, and partial occlusion | 20.24 s |
| [Bulgarian badger family](https://commons.wikimedia.org/wiki/File:Badger_family_with_3_cubs_in_Bulgaria.webm) | New | Night negative control with overlapping animals | 30.12 s |
| [Oregon black bear](https://commons.wikimedia.org/wiki/File:Black_bear_-_trail_camera.webm) | New | Vegetation occlusion and an approaching animal | 64.20 s |

The recordings total **132.96 s**, including **22.40 s** of reviewed empty intervals. The [reference manifest](examples/crossing-study/references.json) contains sources, licenses, input hashes, polygons, manual track IDs and boxes, and exit timestamps.

## Results

| Model | Confirmed exits | Missed exits | ID switches | Median replay alert delay | Average CPU, one core | Peak worker RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 3/5 | 2 | 2 | 0.16 s | 25.9% | 366 MiB |
| YOLO11n | 3/5 | 2 | 1 | 0.40 s | 25.0% | 346 MiB |

- Both models caught the paired zebras and Oregon bear. On the three new sites, each caught **1 of 2** exits. Both missed the distant deer and the infrared Andean bear.
- Each model had **0 observed false alarms in 0.037 camera-hours**, including the reviewed empty intervals. This short exposure leaves the field rate uncertain.
- Raising YOLOv8n from 3 to 5 fps still missed the infrared exit. CPU use on that clip rose from 26.3% to 32.8% of one core. [Infrared follow-up](examples/crossing-study/ir-5fps.json)

**YOLOv8n is the provisional deployment candidate.** It matched YOLO11n on exits and had lower median replay delay. It also detected more cattle in the earlier herd comparison. Target hardware and longer camera sessions still need validation. [Per-session results and model checksums](examples/crossing-study/results.json) · [Marked detail benchmark](MARKED_DETAIL_REPORT.md)

### Adaptive arming follow-up

The strict regression replay reproduced **3/5 exits** and zero false alarms for
each model. With adaptive arming, YOLOv8n detected **4/5 exits** with zero false
alarms on the same 132.96 seconds. The added Andean bear alert occurred at 4.36 s,
0.56 s after the labeled crossing. The roe deer was still missed. The short,
reused sample does not establish a field false-alarm rate.

### Latest adaptive specialist rerun

On 11 December 2026, the current COCO pipeline and the COCO-plus-832-pixel
fine-tuned specialist were rerun on the same five sessions, with adaptive
boundary arming. Both caught **3/5 exits** and missed the roe deer and Andean
bear exits. The combined system recorded **4 ID switches** versus **2** for
COCO alone, with median alert delay of **0.16 s** versus **0.12 s**. Average
CPU rose from **22.18% to 29.53% of one logical core**, peak worker memory from
**162.4 MiB to 256.2 MiB**. No unmatched exit alarms occurred in this brief
test, which is too short to establish a field false-alarm rate. This run does
not support switching models. Its full output is in
[`outputs/improvement-study-20261211/crossings/summary.json`](../outputs/improvement-study-20261211/crossings/summary.json).

Collect longer sessions from unseen sites and evaluate them on the intended
Windows PC before making a model or deployment claim. See the
[footage and labeling guide](DATA_COLLECTION_AND_LABELING.md).

### Fence-scheduled bear and deer supplement

On 13 December 2026, a paired replay with strict crossing rules compared
COCO alone to COCO plus the expanded bear/deer detector at 640 px. The
optional fence policy recovered the roe deer and infrared Andean bear,
bringing confirmed exits from **3/5 to 5/5**. Both runs had zero unmatched
exit alerts. Identity switches fell from three to one. Mean CPU was 22.18%
versus 26.71% of one logical core, and sampled peak worker RAM was 334.4 MiB
versus 459.5 MiB. This is a regression result on reused development footage.

[Configuration](OPERATIONS.md#bear-and-deer-coverage-for-a-wildlife-fence)

### Compressed infrared and memory follow-up

On 14 December 2026, the optional compact infrared detector recovered
the exit on the heavily compressed copy, bringing the seven-clip total
from **5/6 to 6/6 exits** with zero false exit alerts. Peak sampled RAM
fell from 459.5 to 439.2 MiB across the suite, and from 403.7 to 321.3 MiB
on the compressed clip. COCO stayed active and the cattle control
produced zero wildlife presence alerts. [Seven-clip report](COMPRESSED_IR_REPLAY.md)

## Scoring

1. Set the polygon and label animals before comparing models. Record the last frame at or inside the boundary and the first clearly outside frame.
2. Match one prediction to one manually labeled animal at a minimum box overlap (IoU) of 0.50. A later match with a different track ID counts as an identity switch. Hidden gaps are excluded from box matching. The badger clip is scored for alarms only.
3. Match each alarm to one exit by the same animal within 3 seconds of the first outside frame. Count unmatched alarms against the replay duration to calculate false alarms per camera-hour.
4. Measure alert delay from the first labeled outside frame to the alarm frame. The logs separately record receipt-to-alert processing time. These replay measurements exclude camera exposure and network transit.
5. Count exit alerts within verified negative intervals separately. The
   negative denominator is the sum of those intervals or the duration of a
   verified negative-only full clip. With zero alerts in \(T>0\) verified
   negative camera-hours, the one-sided 95% Poisson upper bound is
   \(-\ln(0.05)/T \approx 2.996/T\). A run with no verified negative
   exposure reports the bound as unavailable.

## Reproduce on the target device

Run from the repository root in a 64-bit Python environment. Replace `MEDIA_DIR` with the directory of exact prepared files and replace both ONNX placeholders with model paths. Input hashes and frame counts are checked against the manifest. [Headless requirements](../requirements-edge.txt) · [Evaluation script](../scripts/evaluate_crossings.py)

```bash
python -m pip install -r requirements-edge.txt
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json "MEDIA_DIR" --model "yolov8n=YOLOV8_ONNX" --model "yolo11n=YOLO11_ONNX" --profile "Low power" --max-alert-delay 3.0 --output outputs/target-crossings
```

Omit `--session` to evaluate all recordings. Add `--session ir-peru` to select the Peru clip. The runner processes one model at a time and writes track traces, alarm logs, and `summary.json` under the output directory. Mean CPU is weighted by replay time, with 100% representing one logical core.

The default `--boundary-arming strict` reproduces the original boundary rules.
Use `--boundary-arming adaptive` for a separate comparison of high-confidence
late crossings on the same manifest.

The prepared inputs are full-length H.264 recordings at 25 fps, CRF 22, with their width capped at 1280 px and audio removed. The table links to the originals. Re-encoding can change checksums, even with the same visible settings. For a newly prepared set, verify timing and frame counts against the labels and use a separate manifest with the new hashes. Report that run separately from the checked-in results. For field validation, use longer recordings from unseen cameras on the intended hardware, with both sides of each boundary visible.

## Planned schedule comparison

Freeze COCO weights, the auxiliary model, polygons, sampling, tracker, alert
rules, and hardware limits before testing. Compare `coco_only`,
`periodic_aux`, and `selective_recheck` on the same complete sessions.
Use equal scan allowances for the two auxiliary schedules. Check executed scan
counts because a discard can prevent a scheduled scan. Count each original
crossing once and report compressed derivatives as paired conditions. See the
[commands and field definitions](../REPRODUCIBILITY.md#planned-site-disjoint-comparison).
