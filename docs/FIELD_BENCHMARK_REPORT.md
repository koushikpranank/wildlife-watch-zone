# Wildlife Watch Zone field benchmark

9 December 2026 · Application baseline `69256ac` · CPU-only replay · Eight public clips

## Summary

The current app issued a wildlife alert in **3 of 7 wildlife clips**, including **1 of 4 infrared clips**. One of those three alerts was triggered by a wild boar labeled as a bear. There was no wildlife alert in the single cattle-only control. This is a small diagnostic test, so the results describe these clips.

Reducing the analysis rate from **5 to 3 frames per second** at the existing 416 px input cut average process CPU by **29.2%** in a paired test. The zebra and the night bear still alerted in both repeats, around 0.3 seconds later. Combining the slower rate with a 320 px input used 40.2% less CPU and missed the bear twice. The most promising night result came from MegaDetector, which flagged a generic animal in **14 of 15 reviewed frames with visible animals**. It also flagged cattle and needs a separate wildlife decision.

## Footage and references

The eight excerpts total 71 seconds. Each begins at the start of the original and ends at the listed time. The infrared clips come from actual camera-trap recordings. The complete manifest gives credit, filenames, licenses, and all 37 frame review timestamps and annotations. [Source manifest](examples/field-benchmark/sources.json)

| Excerpt | What it tests | Original source |
| --- | --- | --- |
| Day cattle, 0–8 s | Crowd overlap and distant cattle. Wildlife-negative control. | [USDA / Kirsten Strough, Idaho](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm) |
| Day zebra, 0–8 s | A supported species with two overlapping animals. | [Masum-al-Hasan Rocky, Nairobi National Park](https://commons.wikimedia.org/wiki/File:Zebra_at_Nairobi_National_Park.webm) |
| Day warthog, 0–8 s | A species outside the model's label list. | [NESTLER v4, Warthog.zip](https://zenodo.org/records/17036940) |
| Day wild boar, 0–8 s | Several animals and partial views. | [Wild Album, INBO and UHasselt](https://album.wildlabs.net/) · [Direct footage](https://album.wildlabs.net/assets/images/wild-boar-inbo.mp4) |
| IR bear, Ecuador, 0–8 s | Close-up and partly visible bear before dawn. | [Andean bear archive, Francisco Sanchez.zip](https://zenodo.org/records/19964656) |
| IR bear, Peru, 0–9 s | Evening footage. The bear moves out of view. | [Andean bear archive, Danilo Vasquez.zip](https://zenodo.org/records/19964656) |
| IR fox, 0–8 s | Unsupported species in low-contrast IR. | [NESTLER v4, Foxes-Vultures-Ravens-Jackals_Classification.zip](https://zenodo.org/records/17036940) |
| IR jackal, 0–14 s | Unsupported species, intermittent view and blur. | [NESTLER v4, Foxes-Vultures-Ravens-Jackals_Classification.zip](https://zenodo.org/records/17036940) |

## What the current app found and missed

The live worker replayed each recording at normal speed, with a full-frame watch zone and default settings. It uses YOLOv8n weights trained on the general-purpose COCO dataset. Its wildlife alert group includes elephant, bear, zebra and giraffe. A wildlife alert required a detection score of at least 0.60 with wildlife present in the current sample and in three of the last five samples. The table uses the time within each clip. Some animals were already visible at the start, so these offsets do not measure delay from entering the scene. [Project configuration](../config.yaml) · [Per-clip replay measurements](examples/field-benchmark/baseline-replay.json)

| Excerpt | Wildlife alert | What happened | Process CPU | p95 frame-to-result |
| --- | --- | --- | ---: | ---: |
| Day cattle | None | Detected cattle and left the wildlife alert quiet. Several distant or overlapping individuals lacked a box. | 47.0% | 76.6 ms |
| Day zebra | 0.40 s | Alerted correctly and found both zebras in all four reviewed frames. | 48.3% | 80.5 ms |
| Day warthog | None | Detected it as cow at 3 s and 5 s, with scores of 0.81 and 0.84. | 42.4% | 75.1 ms |
| Day wild boar | 2.40 s | The alert frame called a boar a bear. Other reviewed frames showed sheep labels. | 37.2% | 77.2 ms |
| IR bear, Ecuador | None | The bear class exists in the model, but none of the four close-up sample frames produced boxes at the detector's 0.45 threshold. | 47.5% | 75.3 ms |
| IR bear, Peru | 4.04 s | Alerted correctly as the bear came into clearer view. Two of the four manually boxed frames matched at 0.60. | 41.9% | 71.7 ms |
| IR fox | None | No boxes at 0.45 in the four reviewed frames. Fox is outside the app's COCO label list. | 43.9% | 81.6 ms |
| IR jackal | None | Only a degraded-view alert at 5.20 s. No boxes at 0.45 in the two reviewed frames with a jackal. Jackal is outside the app's COCO label list. | 46.6% | 81.9 ms |

### Distant and overlapping cattle

At the 0.45 detector threshold, the current 416 px model returned 9 cattle boxes at 3 s into the Idaho clip. The same frame yielded 6 at 320 px and 16 at 640 px. At the stricter 0.60 score used by the alert logic, the counts were 1, 4, and 11 for 320, 416, and 640 px respectively. Across four audited frames, 640 px had 35 boxes at 0.60, compared with 15 at 416 px. These are model box counts. Heavy overlap prevented a reliable inventory of individual cattle on every reviewed frame. This motivates testing a larger crop of the distant pasture against manually counted cattle. [Frame audit](examples/field-benchmark/frame-audit.json)

## Night experiments

In the selected-frame audit, a correctly labeled box had to overlap its manual reference by at least half of their combined area and meet the 0.60 score. The species-specific check used eight zebra boxes across four frames and four bear boxes from the Peru sequence. Close-up frames and unsupported species were used for the separate presence check.

| YOLOv8n configuration | Correct zebra boxes | Correct Peru bear boxes |
| --- | ---: | ---: |
| 416 px baseline | 8/8 | 2/4 |
| 320 px input | 6/8 | 1/4 |
| 640 px input | 8/8 | 2/4 |
| 416 px with local contrast enhancement (CLAHE) | 8/8 | 1/4 |

- **More detail helped in some frames.** At 640 px, a third Peru bear box matched with a score of 0.51, below the current 0.60 alert score. The Ecuador bear, fox, and jackal still yielded no boxes at 0.45 in the reviewed frames. [Frame audit](examples/field-benchmark/frame-audit.json)
- **Contrast enhancement left night alert coverage at 1/4 clips.** The Peru clip triggered at 3.60 s with enhancement versus 4.04 s in the separate baseline pass. At 3.50 s, enhancement called the bear an elephant at 0.77 and reduced correct bear boxes from two to one in the annotated sample. This setting remains a benchmark option. [IR contrast replay](examples/field-benchmark/night-contrast.json)
- **The compact camera-trap model recovered most visible animals.** At 640 px and a 0.30 minimum score, MegaDetector v6 Compact marked an animal in 4/4 Ecuador bear, 5/5 Peru bear, 4/4 fox, and 1/2 jackal frames. The missed jackal frame was motion-blurred. It produced no animal boxes in the six reviewed IR frames without a visible animal, and it did flag cattle. This measures generic presence on selected frames. Exact species classification and false alarms per hour need separate testing. The checkpoint's training overlap with these sources could not be verified. [Frame audit](examples/field-benchmark/frame-audit.json) · [Microsoft MegaDetector](https://github.com/microsoft/MegaDetector) · [MDV6-YOLOv10-c checkpoint](https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1)

### Low-quality stream test

I re-encoded the cattle, zebra and Peru bear clips at 480×270 and H.264 CRF 38, a heavy compression setting. The resulting clips were 28–39 kb/s and kept the original 25 fps. This tests resolution and compression together while applying the same 416 px / 5 fps analysis as before. On the lower-quality clips, the zebra still alerted and matched 7/8 boxes at 0.60. The Peru bear went from 2/4 to 0/4 matching boxes and the live alert disappeared. The cattle had 10 qualifying detections across the four reviewed frames, compared with 15 on the standard input. It is worth testing the actual camera substream before using it for night alerts. [Compressed replay results](examples/field-benchmark/degraded-input-replay.json) · [Compressed frame audit](examples/field-benchmark/degraded-input-audit.json)

## CPU use and ways to reduce it

The eight baseline clips averaged **44.4% of one logical CPU core**, ranging from 37.2% to 48.3%. The paired table uses just the zebra and Peru IR bear clips, with two runs of each profile per clip. The profile order was reversed for the second run. The paired baseline is the denominator for the savings.

| Live profile | Mean process CPU | Relative CPU saving | Zebra alerts | IR bear alerts | Across-run p95 range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 416 px, 5 fps (baseline) | 39.5% | — | 2/2 | 2/2 | 72.6–81.6 ms |
| 416 px, 3 fps | 28.0% | 29.2% | 2/2 | 2/2 | 72.0–82.5 ms |
| 320 px, 5 fps | 30.7% | 22.3% | 2/2 | 2/2 | 63.0–74.6 ms |
| 320 px, 3 fps | 23.6% | 40.2% | 2/2 | 0/2 | 66.8–72.2 ms |

The **416 px / 3 fps** profile is the first lower-CPU setting to try on the intended device. In this pair it added 0.24–0.28 s to the zebra alert and 0.32 s to the bear alert. Short visits may be harder to confirm at 3 fps because three qualifying samples take longer. The 320 px input issued a Peru alert earlier in these replays, while matching fewer actual bear and zebra boxes at 0.60 in the frame audit. Keep 416 px when animals are small or overlap. [Paired CPU and alert logs](examples/field-benchmark/cpu-pairs.json)

CPU was measured as process CPU time divided by paced wall time on an Apple M4 Pro. A reading of 100% represents the work of one fully used logical core. The measurement starts after warm-up at the first received frame. It includes the decoder, model, frame rendering, JPEG generation and logging in the worker process. PyTorch was configured for two threads. After initialization OpenCV reported a limit of 12 threads. The p95 values estimate how long it took for 95% of sampled frames to go from capture by the worker to an available result. They exclude network and browser delay and the time needed to confirm multiple samples. The tests used H.264 file replay at 25 fps, with CPU decoding. Power and long-run resource use were outside this test.

A separate one-run comparison on cattle and the Peru bear measured the cost of the larger inputs. At 5 fps, 640 px YOLOv8n increased CPU by about 42% on average. MegaDetector used about 2.1 times as much CPU as the 416 px baseline. This supports testing larger passes on selected regions or frames before running them continuously. MegaDetector's generic animal label intentionally did not produce a wildlife alert in this comparison. [Model cost replay](examples/field-benchmark/model-cost.json)

| Model and input, 5 fps | Cattle CPU | Peru bear CPU |
| --- | ---: | ---: |
| YOLOv8n, 416 px | 39.2% | 34.7% |
| YOLOv8n, 640 px | 53.8% | 51.3% |
| MegaDetector Compact, 640 px | 79.3% | 76.0% |

### Next CPU experiments

1. **Set a lower frame rate at the source.** Compare 25 fps input against a camera or recorder's lower-rate H.264 substream while preserving the original recording. Fewer frames arrive for decoding, on top of processing only three samples per second. Use a substream with enough pixels for the smallest target in the zone. [Frigate camera configuration guidance](https://docs.frigate.video/frigate/camera_setup/)
2. **Keep the overview and spend detail on the fence line.** Evaluate the app's existing adaptive crop against full-frame 416 px and 640 px for distant animals. This pilot used a whole-frame watch zone, so there was no additional detail crop. Record crop passes and separate decode, inference, preview, and evidence costs on the deployment device.
3. **Measure model formats on the target CPU.** Run the same clips through PyTorch, ONNX Runtime in full precision, and a calibrated INT8 export. INT8 stores model values with fewer bits. Verify that the faster candidate keeps its night and small-animal results on the same test clips. Compare thread settings, peak memory, sustained CPU, and alert delays on a low-end x86 or ARM machine. [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

## What to improve before a field trial or paper

1. **Fix the label coverage and include an uncertain state.** Add classes for the relevant local wildlife, plus livestock, people, and an animal-unknown review state. Test a compact camera-trap detector with a small second model that decides whether the detected animal is wildlife, livestock, or uncertain. Compare that design to a single lightweight detector fine-tuned on the same data.
2. **Fine-tune on recordings from the intended cameras.** Label individual boxes for day CCTV, visible-light nights, and real infrared nights. Include boar and other target wildlife, small animals near the boundary, animals hiding behind others, livestock-only scenes, vegetation, insects near IR lights, and empty scenes. Apply realistic blur, compression, and low-light variation to training data. Separate training, validation, and test by site and camera session, and keep this public pilot out of training for any direct rerun comparison. Tune score and event thresholds on validation data.
3. **Measure alert behaviour on held-out cameras.** Report wildlife events detected, false alerts per camera-hour, time from visible entry to alert, accuracy of individual animal boxes split by size and lighting, process CPU, and memory. Include separate strata for day RGB, night RGB and IR, and record the sensor, resolution and bitrate. Include long background clips and sessions with both livestock and wildlife. Use actual authorized RTSP or USB inputs on the intended low-end machine.
4. **Frame the research contribution around the CPU and alert trade-off.** Test whether a day/night-aware detector and targeted crops improve detection on unseen cameras at a fixed CPU limit and false-alert rate. Compare the current YOLOv8n baseline, a fine-tuned compact model, and the camera-trap detector plus second-stage classifier. Report uncertainty across cameras and ablate each change. This pilot motivates that question. Its short clips and single host provide no field reliability estimate.

Deployment defaults stayed at 416 px and 5 fps after the benchmark. No model was fine-tuned on the evaluation clips.

## Reproduce the benchmark

Use the manifest to download the original files, select the named members of each archive, and create one clip for each manifest entry. For an equivalent replay, transcode from the beginning to the listed end time using H.264 at 25 fps, a width cap of 1280 px, CRF 23 and no audio. Keep the original licenses and retain original recordings separately. The saved JSON records the exact hashes of the replay inputs.

```bash
ffmpeg -i INPUT -t SECONDS -vf "scale='min(1280,iw)':-2,fps=25" \
  -an -c:v libx264 -crf 23 CLIP.mp4

python scripts/benchmark_live_field.py docs/examples/field-benchmark/sources.json CLIPS \
  --mode paced --output outputs/field-benchmark/baseline-all

python scripts/benchmark_live_field.py docs/examples/field-benchmark/sources.json CLIPS \
  --mode paced --output outputs/field-benchmark/cpu-pairs \
  --only-clips day-zebra ir-bear-peru --profiles baseline rate-3 size-320 economy --repeats 2

python scripts/benchmark_live_field.py docs/examples/field-benchmark/sources.json CLIPS \
  --mode audit --output outputs/field-benchmark/audits \
  --profiles baseline size-320 detail-640 night-clahe camera-trap \
  --camera-trap-weights /path/to/MDV6-yolov10-c.pt

python scripts/benchmark_live_field.py docs/examples/field-benchmark/sources.json CLIPS \
  --mode paced --output outputs/field-benchmark/night-contrast --profiles night-clahe \
  --only-clips ir-bear-ecuador ir-bear-peru ir-fox ir-jackal

python scripts/benchmark_live_field.py docs/examples/field-benchmark/sources.json CLIPS \
  --mode paced --output outputs/field-benchmark/model-cost \
  --profiles baseline detail-640 camera-trap --only-clips day-cattle ir-bear-peru \
  --camera-trap-weights /path/to/MDV6-yolov10-c.pt
```

For the low-quality test, repeat both modes with only `day-cattle day-zebra ir-bear-peru` after running `ffmpeg -i CLIP.mp4 -vf scale=480:-2 -c:v libx264 -crf 38 -an DEGRADED/CLIP.mp4` on each of the three clips. Use the degraded directory in place of `CLIPS` and keep their filenames.

The tests used PyTorch 2.13.0, Ultralytics 8.4.231 and OpenCV 4.13.0. YOLOv8n weights SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. MegaDetector weights SHA-256 `21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7`. [Benchmark code](../scripts/benchmark_live_field.py)
