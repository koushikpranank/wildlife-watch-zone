# IEEE artifact reproducibility

Recorded evidence is listed by input. The generator's Git HEAD does not pin uncommitted files from any benchmark run.

- Generator Git HEAD: `f5c389239181fd5aeed7ccf200712db242330f5b`.
- Scoring protocol: [docs/CROSSING_STUDY.md](docs/CROSSING_STUDY.md).
- Historical protocol SHA-256 recorded when the artifacts below were generated:
  `7a2734e29a4fd78dcc04e5cb6e238cf27a2f4b51dd0719ab32902b4f96c9a975`.

Recorded arguments rendered for a POSIX shell.

```sh
python scripts/generate_ieee_artifacts.py --operating-results outputs/verification/windows-benchmark.R4c4pX/linux-2cpu-2g/results_windows.json --tracker-results outputs/verification/schedule-ablation.jhZUIo/final-trackers/summary.json --manifests outputs/verification/windows-benchmark.R4c4pX/manifests --tracker-command 'python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json outputs/crossing-study/media --model coco=outputs/marked-detail/models/yolov8n.onnx --session zebra-control --profile "Low power" --schedule selective_recheck --max-aux-scans-per-hour 1200 --night-specialist outputs/night-model-pilot/training-expanded/candidate/weights/best.onnx --specialist-size 640 --tracker current --tracker iou_only --tracker bytetrack --primary-cache outputs/verification/schedule-ablation.jhZUIo/cache --output outputs/verification/schedule-ablation.jhZUIo/final-trackers'
```

## Benchmark input

- Report: `results/results_windows.json`.
- Report SHA-256: `7a41a5e368e39e1d7405f8f8ef5e1d3162465fd4a2e1590410f538e63e071d54`.
- Recorded run Git HEAD: `f5c389239181fd5aeed7ccf200712db242330f5b`.
- Recorded run mode: `smoke`.
- Recorded host: `macOS-27.2.1-arm64-arm-64bit`.
- ONNX SHA-256 for `weights` (`outputs/marked-detail/models/yolov8n.onnx`): `02e1c78f305e8590cdc13e1149f410b2f1eb4651a6da68704b52c488d98640c1`.
- Effective manifest at run time: `outputs/verification/windows-benchmark.R4c4pX/manifests/holdout.json`.
- Recorded tuning manifest SHA-256: `23f0d7cdc90623ddfbcea7aee456c2df8c7f0af3ce392b17b3278de26626fe81`.
- Tuning site IDs in verified `outputs/verification/windows-benchmark.R4c4pX/manifests/tuning.json`: none declared.
- Recorded holdout manifest SHA-256: `199de155cf16a4b135bf9935f96f2cd734c45482b383c0d50470436b6e224d8c`.
- Holdout site IDs in verified `outputs/verification/windows-benchmark.R4c4pX/manifests/holdout.json`: `zebra-development-fixture`.
- Replayed site IDs: `zebra-development-fixture`.

Recorded arguments rendered for a POSIX shell.

```sh
python scripts/benchmark_windows.py --dry-run --max-clips 1 --max-frames 30
```

For a portable replay, set `--dataset` to the root containing the verified manifests.

Effective `WATCH_ZONE_WEIGHTS` or model path: `outputs/marked-detail/models/yolov8n.onnx`.

## Separate operating-point input

- Report: `outputs/verification/windows-benchmark.R4c4pX/linux-2cpu-2g/results_windows.json`.
- Report SHA-256: `ff7a0337573c4d381714c0b5ea4c6b7b2d34b38a77ae2b3739bb94bfd0ba0e35`.
- Recorded run Git HEAD: `unrecorded`.
- Recorded run mode: `benchmark`.
- Recorded host: `Linux-6.10.14-linuxkit-aarch64-with-glibc2.41`.
- ONNX SHA-256 for `aux_weights` (`/repo/outputs/night-model-pilot/training-expanded/candidate/weights/best.onnx`): `55d7bb994ff1468d97798d37142c84c9add37bc3ecfe52b8c4d18f3eb93d58e1`.
- ONNX SHA-256 for `weights` (`/repo/outputs/marked-detail/models/yolov8n.onnx`): `02e1c78f305e8590cdc13e1149f410b2f1eb4651a6da68704b52c488d98640c1`.
- Effective manifest at run time: `/repo/outputs/verification/windows-benchmark.R4c4pX/manifests/holdout.json`.
- Recorded tuning manifest SHA-256: `23f0d7cdc90623ddfbcea7aee456c2df8c7f0af3ce392b17b3278de26626fe81`.
- Tuning site IDs in verified `outputs/verification/windows-benchmark.R4c4pX/manifests/tuning.json`: none declared.
- Recorded holdout manifest SHA-256: `199de155cf16a4b135bf9935f96f2cd734c45482b383c0d50470436b6e224d8c`.
- Holdout site IDs in verified `outputs/verification/windows-benchmark.R4c4pX/manifests/holdout.json`: `zebra-development-fixture`.
- Replayed site IDs: `zebra-development-fixture`.

Recorded arguments rendered for a POSIX shell.

```sh
python scripts/benchmark_windows.py --dataset outputs/verification/windows-benchmark.R4c4pX --weights outputs/marked-detail/models/yolov8n.onnx --aux-weights outputs/night-model-pilot/training-expanded/candidate/weights/best.onnx --max-aux-scans-per-hour 1200 --specialist-size 640 --profile 'Low power' --ort-threads 1 --max-memory-mb 1500 --output /reports
```

## Tracker ablation input

- Report: `outputs/verification/schedule-ablation.jhZUIo/final-trackers/summary.json`.
- Report SHA-256: `daf500a8e75e1ddc6253cb3f29c8be60f421aa979a0c05f4c3dee96405e3f03f`.
- Recorded run Git HEAD: `unrecorded`.
- Session IDs and detection caches:
  - `zebra-control` uses `scheduled-d515e63c6f45d2d6907cfbc8afd7bece40cf479507d089a2b141f382bb55fad7.jsonl`.
- Primary ONNX SHA-256: `02e1c78f305e8590cdc13e1149f410b2f1eb4651a6da68704b52c488d98640c1`.
- Auxiliary ONNX SHA-256: `55d7bb994ff1468d97798d37142c84c9add37bc3ecfe52b8c4d18f3eb93d58e1`.

Evaluator command supplied from the execution transcript.

```sh
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json outputs/crossing-study/media --model coco=outputs/marked-detail/models/yolov8n.onnx --session zebra-control --profile "Low power" --schedule selective_recheck --max-aux-scans-per-hour 1200 --night-specialist outputs/night-model-pilot/training-expanded/candidate/weights/best.onnx --specialist-size 640 --tracker current --tracker iou_only --tracker bytetrack --primary-cache outputs/verification/schedule-ablation.jhZUIo/cache --output outputs/verification/schedule-ablation.jhZUIo/final-trackers
```

The ByteTrack adapter uses the optional `supervision==0.25.1` package.

Session IDs in a tracker report identify the evaluated recordings. Split assignments require a verified split manifest.

## Crossing-study command template

The protocol's command template is listed here for reference.

```sh
python -m pip install -r requirements-edge.txt
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json "MEDIA_DIR" --model "yolov8n=YOLOV8_ONNX" --model "yolo11n=YOLO11_ONNX" --profile "Low power" --max-alert-delay 3.0 --output outputs/target-crossings
```

## Interpretation

- Development fixtures and smoke runs provide regression coverage. A declared split name alone does not establish unseen-site evaluation.
- Operating points use complete original replays. Negative exposure is counted from measured negative-window metrics, verified negative-only clips, or verified empty intervals in a complete zero-alert clip.
- Windows telemetry requires a complete report whose recorded OS is Windows.
- LaTeX fragments use `table*` and require `\usepackage{booktabs}` in an IEEEtran document.

## Planned site-disjoint comparison

The zebra fixture above is a development clip even though the test harness
reads it from a file named `holdout.json`. Native Windows CCTV and independent
held-out results are pending. Use a fresh dataset root, freeze the full
training/tuning/test site assignments before preparing footage, and confirm
that the runtime manifests agree with those assignments. A compressed or
trimmed version inherits the original's site and split. Keep derivatives in
a separate paired report so the same crossing and exposure are counted once
in the main totals.

Replace the uppercase placeholders with local values. Use the same verified
dataset, profile, and model weights for all three schedules. Set and record
the CPU ceiling on the host. The memory flag limits sampled worker RSS.

```sh
python scripts/validate_dataset_split.py "DATASET_DIR"
python scripts/benchmark_windows.py --dataset "DATASET_DIR" --dry-run
python scripts/benchmark_windows.py --dataset "DATASET_DIR" --weights "COCO_ONNX" --aux-weights "AUX_ONNX" --max-aux-scans-per-hour SCAN_CAP --profile "Low power" --ort-threads ORT_THREADS --max-memory-mb RAM_LIMIT_MB --output outputs/frozen-holdout/paced
```

The paced runner measures replay. For a separate shared-detection tracker
ablation, use a crossing evaluator manifest for the same frozen sessions.
Verify the media hashes and label timestamps against the split manifest.

```sh
python scripts/evaluate_crossings.py "CROSSING_REFERENCES_JSON" "MEDIA_DIR" --model "coco=COCO_ONNX" --schedule selective_recheck --max-aux-scans-per-hour SCAN_CAP --night-specialist "AUX_ONNX" --profile "Low power" --tracker current --tracker iou_only --tracker bytetrack --primary-cache outputs/frozen-holdout/cache --output outputs/frozen-holdout/trackers
```

| Measurement | Where to read it |
| --- | --- |
| Schedule and executed auxiliary scan opportunities | `schedule`, `aux_scans_used`, and `max_aux_scans_per_hour`. An opportunity is a scheduled recheck, which may contain more than one model pass. Compare executed counts as well as the configured allowance. |
| Site, lighting, and provenance | `camera_site_id`, `lighting_mode`, and `source_clip_id` in clip rows. Record manifest scope, hashes, and the original/derived relationship. Legacy crossing manifests infer IR from the `infrared` or `ir` condition if lighting is omitted. Declare lighting explicitly in new manifests. |
| Confirmed exits and alert delay | `matched_exits`, `missed_exits`, `fence_id_switches`, and `matched_exit_delay_median_ms`/`matched_exit_delay_p95_ms` in paced summaries. Cached scoring calls the same source-time event latency `latency_median_ms`/`latency_p95_ms`. Median and p95 cover matched events only. |
| False alerts and verified exposure | `false_alerts_per_scored_camera_hour` uses all scored time. `negative_camera_seconds`, `negative_camera_hours`, and `negative_alerts` describe verified negative exposure. `negative_alerts_95pct_upper_per_camera_hour` is `-ln(0.05)/T` for zero observed alerts and positive exposure. JSON uses null and CSV leaves the field blank when the bound is unavailable. |
| Replay load and drops | `mean_process_cpu_pct` and `peak_process_cpu_pct` use a one-logical-core scale. `peak_rss_mb` is sampled in decimal MB. `dropped_frame_rate_pct` measures discards after selection. `skipped_by_sampling` counts planned skips separately. Cached source-time scoring does not measure real-time load or capture drops. |

The paced report includes per-clip rows, site/lighting groups, and schedule
totals. Main paper tables use complete original recordings. Bounded dry
runs verify the wiring and produce no crossing accuracy or verified negative
exposure. Use a separate `--output-root` per run when calling the IEEE
artifact generator so it preserves this historical record. Live CCTV
diagnostics and looped soaks are separate checks. Soak
negative counts include all external alert types in the known-empty portion.
Repeated playback measures sustained load and cannot establish a field
false-alert bound. Review `tracks.jsonl` and the evaluator's `event_review`
for detection, tracking, or fence-rule failures. Leave ambiguous cases open.
