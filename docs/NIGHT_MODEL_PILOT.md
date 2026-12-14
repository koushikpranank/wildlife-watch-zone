# Night and distant-animal model pilot

## Training data

The pilot started from the existing COCO-pretrained YOLOv8n checkpoint and fine-tuned a compact detector with two output labels, `bear` and `deer`. The public ENA24 boxes represent American black bears and white-tailed deer. The crossing study tests how the detector transfers to an Andean bear and a roe deer in footage from different sources. [ENA24-detection](https://lila.science/datasets/ena24detection) · [Crossing recordings and labels](examples/crossing-study/references.json)

The training split includes 221 bear images, 101 deer images, and 84 frames labeled with other classes that act as background for this model. It includes 124 bear or deer boxes covering at most 2.5% of their source frame. Of the 406 training images, 269 have low color variation, including 233 target images. Sample review confirmed real night camera-trap frames. Low color variation is a proxy for grayscale footage because the annotations do not specify which images used infrared. The validation split contains 69 bear and 60 deer images. Public image IDs were grouped into contiguous ranges with unused guard bands between splits. The source lacks camera IDs, so this split cannot establish site independence within ENA24. The separate video benchmark recordings were excluded from training and checkpoint selection.

We trained for 14 epochs at 416 pixels, with a batch of 12, AdamW, seed 42, and the first eight model layers frozen. PyTorch ran on the Apple M4 Pro CPU. The selected checkpoint achieved a validation mean average precision at 50% box overlap of 0.693, with 0.871 for bear and 0.516 for deer. These scores describe the ENA24 validation boxes. The resulting dynamic ONNX model is approximately 12 MiB and uses CPU inference.

The expanded candidate started from the ENA24 checkpoint. It adds 93 Andean bear training images from six Bolivian camera locations and 18 validation images from one separate location, plus 102 Open Images deer training photos. Of the new deer images, 57 have a labeled deer box occupying at most 6% of the frame. We fine-tuned for eight more epochs at 416 pixels using AdamW with an initial learning rate of 0.0006. The expanded model saw 601 training images and 147 validation images in total. [Wildlife Conservation Society boxes](https://lila.science/datasets/wcscameratraps) · [Open Images annotations](https://storage.googleapis.com/openimages/web/download_v7.html)

## Replay comparison

The experiment compares the current detector, the specialist alone, and a combined detector that runs both on each sampled frame. The combined variant suppresses a specialist prediction when it overlaps a different qualifying primary label by at least 0.50. Both models keep the strongest box when the label is the same. All three variants use the same live worker, 416-pixel input, Low power profile targeting three samples per second, and adaptive fence settings. Detail crops and the generic night review are off to isolate the detector comparison. The five original recordings contain five hand-labeled exits over 132.96 seconds. The guards also include a separately scored compressed copy of the Andean bear recording and an eight-second cattle-only clip. [Scoring method](CROSSING_STUDY.md)

| Setup | Matched exits | Unmatched exit alerts | Median alert delay | Average CPU, one core | Peak worker RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current COCO YOLOv8n | 3/5 | 0 | 0.16 s | 16.7% | 163.6 MiB |
| ENA24 specialist | 2/5 | 0 | 0.48 s | 18.0% | 162.2 MiB |
| Current + ENA24 specialist | 4/5 | 0 | 0.28 s | 23.7% | 187.2 MiB |
| Current + expanded specialist | 4/5 | 0 | 0.26 s | 23.9% | 185.1 MiB |
| Current + expanded specialist at 832 px | 5/5 | 0 | 0.36 s | 34.9% | 230.1 MiB |

The combined setup kept both zebra exits and the black bear exit. It added the infrared Andean bear exit 0.56 s after the labeled crossing. The watch-zone alert for the infrared bear moved from 4.32 s to 1.00 s into the recording. The roe deer remained undetected through the alert pipeline. The standalone specialist recorded both bear exits and lost both zebra exits. Across the five recordings, the current model and the combined setup generated six and seven wildlife presence alerts, respectively. Each produced zero wildlife presence alerts in the 22.40 seconds of verified empty footage.

With the expanded model, deer average precision on the same ENA24 deer validation set rose from 0.516 to 0.625 at 50% box overlap. In the distant-deer clip, the expanded combined detector matched 5 of 15 labeled sampled boxes, compared with zero for the other setups. The last matching detection was at 1.32 s. The first manually confirmed outside observation was at 3.40 s. The expanded detector still produced no deer exit or presence alert at 416 pixels. It recorded three identity switches across the five recordings, compared with two for the current detector and one for the original combined variant.

In the compressed infrared guard, the current detector and the ENA24 specialist alone generated no alerts. The combined setup generated a presence alert at 1.32 s and missed the exit. The standalone specialist generated one false wildlife presence alert on cattle at 2.84 s. The current detector and the combined setup generated zero on that clip. [Public cattle and infrared sources](examples/field-benchmark/sources.json)

CPU is process CPU time divided by replay wall time, weighted across clips. Peak RAM is the highest sampled resident memory across the separate worker processes. These figures include decoding, inference, annotation, and event logging on an Apple M4 Pro with 24 GiB RAM. The browser, camera network, and target low-power hardware are outside this measurement.

### Input resolution on the two originally missed exits

This follow-up kept the current detector at 416 pixels and increased only the expanded specialist's input. The higher sizes were tested after reviewing the 416-pixel misses, so these are exploratory comparisons on the same recordings.

| Specialist input | Labeled deer samples matched | Deer watch-zone alert | Deer exit delay | Andean bear exit delay | CPU, one core | Peak worker RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 416 px | 5/15 | None | Missed | 0.56 s | 23.7% | 185.0 MiB |
| 640 px | 10/15 | 1.32 s into the clip | Missed | 0.56 s | 27.7% | 201.6 MiB |
| 832 px | 12/15 | 0.68 s into the clip | 0.64 s | 0.56 s | 33.3% | 223.6 MiB |

The 832-pixel deer alert followed two qualifying outside observations on the same track. The bear alert used the adaptive rule that accepts a decisive outside observation after credible inside observations. The independent frame audit at the first labeled outside deer frame found an overlapping deer box scoring 0.23 at 416 pixels, 0.32 at 640 pixels, and 0.63 at 832 pixels. The deployed decision threshold stayed at 0.60.

### Deployment decision

Keep the current detector active. The 832-pixel variant recovered all five labeled exits and generated zero unmatched exit alerts in the original recordings. It also increased identity switches from two to six and reported a false deer detection in the cattle-only guard. The expanded variants tested on the heavily compressed infrared bear clip produced no alert. At 832 pixels the combined worker used about 2.1 times the current model's CPU and 66.5 MiB more peak resident memory on the original recordings. On the cattle guard alone it used 71.9% of one core, compared with 59.9% for the current model.

The 832-pixel setting was chosen after reviewing the evaluation misses. All test clips were excluded from training, but this resolution result needs an independent confirmation set. Repeat it on longer unseen camera sessions and the intended device before using it as the default. Include livestock-only footage, heavily compressed infrared, and distant deer for the promotion comparison.

## Reproduce

Use the model-training environment with PyTorch, Ultralytics, Pillow, and ONNX for preparation and export. This run used Ultralytics 8.4.231 and PyTorch 2.13.0. Use the CPU environment for replay. The replay used OpenCV 5.1.0 and ONNX Runtime 1.32.0.

```bash
python scripts/prepare_night_pilot.py outputs/night-model-pilot/dataset
python scripts/train_cpu_candidate.py outputs/night-model-pilot/dataset/dataset.yaml \
  --model yolov8n.pt --device cpu --output outputs/night-model-pilot/training \
  --epochs 14 --imgsz 416 --batch 12 --freeze 8
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json /path/to/crossing-clips \
  --model current=/path/to/current-yolov8n.onnx \
  --night-specialist outputs/night-model-pilot/training/candidate/weights/best.onnx \
  --boundary-arming adaptive --zone-alerts --output outputs/night-model-pilot/crossings
```

The training and benchmark outputs include the downloaded image manifest, training arguments, model weights, replay decision traces, and CPU and memory measurements. The specialist and combined setups run as evaluation variants.

For the expanded run, obtain the WCS bounding-box archive with species classes and the Open Images validation/test box and source CSVs. Use the filenames in [the Open Images preparation script](../scripts/prepare_research_pilot.py).

```bash
python scripts/expand_night_pilot.py outputs/night-model-pilot/dataset \
  wcs_20220205_bboxes_with_classes.zip /path/to/open-images-metadata \
  outputs/night-model-pilot/dataset-expanded
python scripts/train_cpu_candidate.py outputs/night-model-pilot/dataset-expanded/dataset.yaml \
  --model outputs/night-model-pilot/training/candidate/weights/best.pt \
  --output outputs/night-model-pilot/training-expanded --device cpu \
  --epochs 8 --imgsz 416 --batch 12 --freeze 8 --lr0 0.0006 --close-mosaic 2
```

Use the expanded export as `--night-specialist` in the replay command. Add `--variant combined` to compare just the combined setup. Pass `--specialist-size 832` to repeat the high-resolution setting, or add `--session roe-deer --session ir-peru` to run just those clips. The compressed guard uses the original bear clip at 480 px width with the same frame rate and duration, encoded as H.264 at CRF 38.
