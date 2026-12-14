# Fresh night and cattle validation

## Purpose

This report checks whether a fine-tuned 832-pixel bear/deer detector can find
night animals while reducing false wildlife alerts on cattle footage. The
candidate remains separate from the active COCO model; it has not been
switched into production.

## Test footage

- **Cattle:** 21 cattle-only clips from the held-out test split of
  [CattleBehaviours6](https://zenodo.org/records/23064957), covering seven
  recorded behaviors and 190.8 seconds total.
- **Deer:** one 5-second infrared red-deer sequence from the held-out test
  camera (S1/C1) in
  [MammAlps](https://huggingface.co/datasets/amathislab/Prompting-MammAlps).
  Fourteen manually sampled reference boxes are used for the sparse box-match
  count.
- **Bear:** one 8-second infrared bear clip from
  [the public Ecuador footage](https://zenodo.org/records/19964656). It has no
  frame-level reference boxes, so this test checks for a presence alert only.

The replay covers 203.8 seconds in total. No clip contains a hand-labeled
boundary exit, so this is a presence and false-alert check, not an exit-recall
benchmark. The short cattle exposure is not enough to establish a dependable
field false-alarm rate.

## Candidate training and settings

The second candidate starts from the prior bear/deer checkpoint. Training adds
140 empty-label cattle frames (20 from each behavior category) from the
CattleBehaviours6 **training split**, and 63 infrared frames from three other
MammAlps training-camera clips. The test sequences above were not used for
training. Fine-tuning ran for five epochs on CPU at 512 pixels, batch 12,
backbone freeze 8, and learning rate 0.0001. The exported ONNX model is about
12 MB. Its existing validation split reported mAP50 0.680 and mAP50–95 0.477;
these validation scores do not replace the held-out video results below.

The live pipeline keeps the 416-pixel COCO detector and adds an adaptive
832-pixel specialist scan every other sampled frame. Bear proposals use a
0.60 confidence floor and need two specialist sightings. Deer proposals use a
0.20 floor and also need two sightings. A specialist proposal that strongly
overlaps a primary livestock or conflicting non-target box is rejected.
Local CSV and JPEG alert evidence remain unchanged.

## Results

All measurements are from the same CPU replay host and the same 23-session
manifest. CPU is reported as a percentage of one logical CPU core; memory is
sampled peak process RSS.

| Configuration | Cattle false-alert clips | IR bear alert | IR deer alert | Deer box matches | CPU | Peak RSS |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Current COCO model only | 0/21 | Missed | Missed | 0/14 | 13.75% | 183.7 MiB |
| Fine-tuned candidate v2, deer cutoff 0.10 | 2/21 | Detected at 0.32 s | Detected at 2.70 s | 6/14 | 21.50% | 251.1 MiB |
| Fine-tuned candidate v2, adaptive | 0/21 | Detected at 0.32 s | Detected at 2.00 s | 3/14 | 22.26% | 250.3 MiB |

With the final candidate settings, the 21 cattle clips produced zero wildlife alerts during
190.8 seconds of cattle-only footage. The bear was detected; no labeled box
recall can be calculated for it. The deer produced an alert, but only 3 of 14
sparse reference samples matched. One identity switch occurred in the deer
clip. This means the candidate still needs better stable tracking and longer
camera tests.

At a 0.10 deer cutoff, more labeled boxes matched, but two cattle clips raised
false alerts. Raising the cutoff to 0.20 and requiring two sightings removed
those alerts on this test set, at the cost of three fewer box matches. This is
the observed false-alert/recall tradeoff, not proof that the higher cutoff
will work on every camera.

Adaptive scheduling cut specialist scans from 633 in the unpaced 832 pilot to
306 here, and CPU use fell from 32.63% to 22.26% (about 32% lower). Compared
with the current COCO-only run, the specialist uses about 8.5 more percentage
points of one CPU core and 66.6 MiB more peak RSS. These measurements were made
on an Apple M4 Pro, not on a Raspberry Pi or old Windows CCTV server; edge
device suitability has not yet been verified.

## Decision and next steps

Keep the current COCO model active. The candidate improves bear/deer presence
alerts and this small cattle test, but the deer box-match result is weak, the
test exposure is short, and CPU/RAM are higher than the baseline. Before
switching, test complete, hand-labeled crossing sessions from additional sites
and evaluate on the intended low-power hardware. Track misses, false alerts
per camera-hour, ID switches, alert delay, frame drops, CPU, and memory over
long runs.

## Reproduce

After placing the downloaded test media and manifest at the paths shown, run
the commands from the repository root:

```bash
python scripts/evaluate_crossings.py /path/to/manifest.json /path/to/media \
  --model current=/path/to/yolov8n.onnx \
  --night-specialist outputs/night-model-pilot/training-hard-negatives-v2/candidate/weights/best.onnx \
  --specialist-size 832 --specialist-policy adaptive --variant combined \
  --zone-alerts --output outputs/night-model-pilot/reproduced-v2
```

The trained candidate SHA-256 is
`412abc43503a8d90b8865be1605b23d4aaf82a83276d0cd561c56515ca62041b`.
