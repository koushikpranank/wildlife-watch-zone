# Compressed infrared and cattle replay

The optional infrared fence detector recovered the previously missed exit on
the 480 × 270 compressed Peru clip. It uses a 352 px MegaDetector Compact
ONNX pass on small monochrome feeds. A bilateral filter reduces compression
noise before inference. The detector reports a generic animal, and the
hand-labeled reference identifies the Andean bear. The 416 px COCO primary,
livestock overlap checks, and strict observed-crossing rule still apply.

The worker loads one auxiliary detector at a time and warms the primary
model before capture. Headless file replay reuses capture buffers and copies
each selected frame for analysis.

## Seven-clip results

The before and after runs used the same five complete recordings, compressed
copy, and cattle control on an Apple M4 Pro Mac. The repeated bear clip
contributes a second label for the same crossing. Total exposure was 161.20
seconds. Mean CPU is weighted by replay time and expressed as a share of one
logical core. Peak memory is the highest sampled RSS across the workers.

| Metric | Previous fence supplement | Updated fence supplement |
| --- | ---: | ---: |
| Confirmed exits | 5/6 | 6/6 |
| Missed exits | 1 | 0 |
| False exit alerts | 0 | 0 |
| ID switches | 1 | 1 |
| Cattle wildlife presence alerts | 0 | 0 |
| Mean CPU | 25.72% | 25.35% |
| Peak worker RAM | 459.5 MiB | 439.2 MiB |
| Decoded frames | 4,030 | 4,030 |
| Analyzed frames | 487 | 486 |
| Discarded after selection | 0 | 0 |

| Recording | Exits before → after | CPU before → after | Peak RSS before → after |
| --- | ---: | ---: | ---: |
| Zebras | 2 → 2 | 30.85% → 30.99% | 381.6 → 364.1 MiB |
| Roe deer | 1 → 1 | 26.98% → 27.29% | 392.2 → 389.0 MiB |
| Original Peru bear | 1 → 1 | 26.09% → 26.24% | 448.7 → 406.6 MiB |
| Badger family | 0 → 0 | 22.43% → 22.02% | 455.3 → 439.2 MiB |
| Oregon bear | 1 → 1 | 28.34% → 27.38% | 459.5 → 413.5 MiB |
| Compressed Peru bear | 0 → 1 | 17.32% → 16.76% | 403.7 → 321.3 MiB |
| Cattle | 0 → 0 | 30.39% → 32.59% | 406.2 → 382.0 MiB |

The compressed bear alert arrived at 4.68 s, 0.88 s after the labeled exit.
The match covered all eight labeled samples used by the scorer. All 75 unit
tests passed. This short regression run used development footage. Sustained
Windows CCTV performance and field false-alert rates remain unverified.

## Reproduce

Place the prepared clips in two directories and use the same [five-clip
references](examples/crossing-study/references.json) and [control
references](examples/crossing-study/controls.json). The manifests include
sources, labels, checksums, and clip lengths. The detector files are local
inputs. See the [ONNX setup](EXPLAINABLE_SURVEILLANCE.md#start-the-react-dashboard)
and [bear/deer training guide](NIGHT_MODEL_PILOT.md).

Export the installed MegaDetector Compact checkpoint with dynamic inputs
and the built-in end-to-end boxes. The released checkpoint is linked in
the [night validation guide](NIGHT_AND_CCTV_VALIDATION.md).

```bash
python -c 'from ultralytics import YOLO; YOLO("MDV6-yolov10-c.pt").export(format="onnx", imgsz=320, dynamic=True, simplify=False, nms=False, device="cpu")'

args=(--model coco=yolov8n.onnx --profile "Low power" --boundary-arming strict \
  --variant combined --specialist-policy fence --specialist-size 640 \
  --night-specialist bear-deer.onnx --ir-fence-weights MDV6-yolov10-c.onnx)
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json \
  /path/to/crossing-media "${args[@]}" --output outputs/ir-crossings
python scripts/evaluate_crossings.py docs/examples/crossing-study/controls.json \
  /path/to/control-media "${args[@]}" --zone-alerts --output outputs/ir-controls
```

The tested COCO export SHA-256 is
`02e1c78f305e8590cdc13e1149f410b2f1eb4651a6da68704b52c488d98640c1`.
The tested auxiliary ONNX export SHA-256 is
`392d4830a8957f058bd96642278361ce5e814c7b28e25fafb155819366a81063`.
Export metadata timestamps can change a regenerated file's hash.
