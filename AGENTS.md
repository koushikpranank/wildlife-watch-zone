# Wildlife Watch Zone research instructions

These instructions apply repository-wide to IEEE experiment, benchmark, and
manuscript changes. Use the [labeling guide](docs/DATA_COLLECTION_AND_LABELING.md)
for annotation and the [crossing study](docs/CROSSING_STUDY.md) for the existing
replay protocol.

## Directory ownership

| Location | Responsibility |
| --- | --- |
| `src/` and `config.yaml` | Production detection, capture, tracking, fence rules, and configurable defaults. Keep the production COCO model active during candidate experiments. |
| `scripts/` | Experiment entry points. Use `evaluate_crossings.py` and `crossing_metrics.py` for labeled event scoring, `camera_diagnostics.py` for camera health and runtime measurement, and `soak_test.py` for sustained load and known-empty exposure. |
| `tests/` and `.github/workflows/` | Regression tests and CI. Keep tests deterministic and independent of external cameras, model downloads, and private recordings. |
| `docs/examples/crossing-study/` | Versioned reference manifests, manual labels, and published replay summaries. Use separate files for new studies. |
| `docs/` and `docs/paper/` | Protocols, results, and manuscript claims. Tie every quantitative claim to a recorded run or a cited source. |
| `outputs/` | Local run artifacts, including prepared media, telemetry, traces, and evidence. Keep private footage, model files, and credentials out of Git. |
| `app/` and `frontend/` | Dashboard and operator controls. Use the same production rules as headless evaluation when comparing behavior. |

## Split isolation and reproducibility

- Assign each physical site to exactly one of **training**, **validation
  (tuning)**, or **held-out test** before extracting frames or preparing clips.
  Every camera, recording, and time period at that site inherits the assignment.
  Training fits weights, validation selects settings, and test evaluates the
  frozen pipeline. Never use test-site data for training or tuning.
- Keep an original recording and every compressed, resized, cropped, trimmed,
  or otherwise derived version in the same split. Record the parent recording
  ID and hashes so duplicates can be checked. A degraded copy of a crossing is
  a paired condition. Count the underlying crossing once when reporting the
  number of independent events.
- Verify the split manifest for shared site IDs, camera IDs, and recording
  families before running a comparison. Resolve unknown provenance before
  including a session in a held-out claim. If test results guide a change to
  the pipeline or thresholds, treat those sessions as development data and
  use a fresh held-out test for the revised configuration.
- Keep original footage read-only. Record site and camera IDs, source and
  rights, original and prepared SHA-256 hashes, preparation commands, frame
  count, timing, lighting, boundary polygon, track IDs, exit times, and
  verified empty intervals. Mark hidden observations as `null`. Use complete
  sessions, including empty and livestock-only footage.
- Expose every new or changed experimental threshold through an explicit CLI
  flag or named config key. This includes confidence, matching overlap, fence
  margins, confirmation counts, alert windows, and scan scheduling. Record
  effective values and preserve existing defaults unless the study explicitly
  changes them. Freeze thresholds and scoring rules before final testing.

## Verification commands

Run from the repository root with the project's Python 3.11+ environment and
`pytest` installed. For the CPU replay commands, install
`requirements-edge.txt` and provide a local CPU ONNX export.

```sh
python -m pytest -q tests/test_crossing_metrics.py tests/test_boundary.py tests/test_live.py tests/test_engineering_modes.py tests/test_onnx_detector.py
python -m pytest -q tests
python scripts/evaluate_crossings.py --help
python scripts/camera_diagnostics.py --help
python scripts/soak_test.py --help
```

GitHub CI also runs `python tests/test_offline.py` and
`python -m unittest discover -s tests`. Run those commands when checking CI
parity. A passing test suite or help command does not verify a live camera or
establish benchmark results.

### Labeled crossing replay

Replace `MEDIA_DIR`, `COCO_ONNX`, and `CANDIDATE_ONNX` with local paths. Use
a candidate with COCO-compatible labels for the two-model command. For a quick
one-session check, use the first command. Use the second for the full public
regression. For a final held-out evaluation, use the frozen test manifest, its
exact prepared media, and a separate output directory.

```sh
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json "MEDIA_DIR" --model "coco=COCO_ONNX" --session zebra-control --profile "Low power" --boundary-arming strict --max-alert-delay 3.0 --crop-mode off --tracker motion --output outputs/verification/crossing-smoke
python scripts/evaluate_crossings.py docs/examples/crossing-study/references.json "MEDIA_DIR" --model "coco=COCO_ONNX" --model "candidate=CANDIDATE_ONNX" --profile "Low power" --boundary-arming strict --max-alert-delay 3.0 --crop-mode off --tracker motion --output outputs/verification/crossing-regression
```

Use a new output directory for each run. Check `summary.json`, per-session
`result.json`, and `tracks.jsonl`. Investigate checksum or decoded-frame-count
failures without altering the reference to force a pass. Hold sessions,
polygons, hardware, sampling, and scoring constant across variants unless a
setting is the factor under test. Use the [compressed replay report](docs/COMPRESSED_IR_REPLAY.md)
for the specialist and compressed-control commands.

### Camera diagnostics and sustained load

Set `WATCH_ZONE_WEIGHTS` to the local COCO ONNX file before running these
commands. Use `export WATCH_ZONE_WEIGHTS="COCO_ONNX"` in a POSIX shell or
`$env:WATCH_ZONE_WEIGHTS = "COCO_ONNX"` in PowerShell. For RTSP, set
`WATCH_ZONE_CAMERA` privately to an authorized stream URL. Each diagnostic
run takes one source. A replay verifies the local
processing path. Use a live source on the target machine for deployment
measurements. Replace the quoted media placeholders with local recordings.

```sh
python scripts/camera_diagnostics.py --replay "REPLAY_FILE" --seconds 5 --profile "Low power" --output outputs/verification/diagnostics-replay
python scripts/camera_diagnostics.py --webcam 0 --seconds 60 --profile "Low power" --output outputs/verification/diagnostics-webcam
python scripts/camera_diagnostics.py --rtsp-env WATCH_ZONE_CAMERA --seconds 60 --profile "Low power" --output outputs/verification/diagnostics-rtsp
python scripts/soak_test.py --empty "EMPTY_FILE" --mixed "MIXED_FILE" --minutes 30 --interval 1 --profile "Low power" --output outputs/verification/soak
```

Use `--config` with the per-camera fence configuration when measuring fence
alerts. Check `diagnostics.json` and `telemetry.csv` for connection, analyzed
frames, and clean worker shutdown. The soak writes `summary.json` and
`telemetry.csv` inside a run subdirectory. Check positive known-empty exposure
before quoting a false-alarm rate. Score mixed clips with the crossing
evaluator before classifying their alerts.

## Reporting rules

- Record the revision, exact commands, effective settings, weight hashes,
  manifest, hardware, OS, camera input, and run duration. Report matched and
  missed exits, unmatched alerts and camera-hours, ID switches, alert delay,
  CPU, sampled peak RSS, and analyzed frames. Distinguish frames skipped by
  design from frames discarded after selection.
- Label the checked-in public replay and its compressed copy as development
  regressions. Report replay delay separately from live capture-to-alert
  delay. Describe absent hardware or data as unverified. Mac measurements and
  short looped soaks cannot establish Windows CCTV performance or field
  false-alarm rates.
