# Phase 2 implementation and verification

The deployment default remains COCO. The before/after comparison uses the same
dynamic YOLOv8n ONNX weight file, input files, 416 px detector size, Low power
profile, and strict arming. Existing CLI arguments and summary fields remain
usable. The experimental fence options default to off.

## Implemented

| Milestone | Change and test evidence |
| --- | --- |
| Stock grouping and observability | RED exposed dog/cat mapped as livestock and missing timing data. GREEN preserves custom maps and adds captured frames between selections, expired selected frames, long gaps within a capture generation, detection time, and additional passes. |
| Crossing rules | RED reproduced a visible fast exit that needed a second outside sample and a disappearance with no review record. GREEN adds an opt-in short observed exit, an opt-in possible-exit review hint, and optional anchor smoothing. Reconnect resets remain in place. Possible exits appear separately in decision details and are outside confirmed alerts and scoring. |
| Evidence storage and profiles | RED found no bounded trace writer or server profile endpoint. GREEN enforces an opt-in per-session timeline byte limit, reports file failures, and provides read-only storage inventory. Profiles persist atomically on the server with an allowlisted RTSP source reference. Tests check persistence and omission of URL credentials. |
| Alerts and capacity | The dashboard processes all newly available fence events in its recent window and reports background hook acknowledgments, failures, drops, and queue depth. The optional feed cap rejects oversized configurations before starting workers. |
| Diagnostics | The error report now includes full labeled exposure per condition, even when a session has zero errors. Benchmark summary additions are backwards compatible. |

Live analysis and settings, dashboard options, and frontend live/offline screens
were extracted from the oversized modules. The affected production modules
are each under 400 lines. The React build, type check, Python unit suite, and
diff whitespace check passed. The unit suite ran **66 tests**.

## Same five recordings, before and after

All 3,324 source frames were decoded across the five sessions (132.96 seconds),
and both configurations analyzed 401. Values are from one paired Mac replay.
CPU is a percentage of one logical core and RAM is sampled worker RSS.

| Metric | Baseline | Phase 2 |
| --- | ---: | ---: |
| Confirmed exits | 3/5 | 3/5 |
| Unmatched confirmed alarms | 0 | 0 |
| ID switches | 3 | 3 |
| Median confirmed exit delay | 0.20 s | 0.16 s |
| Weighted CPU | 23.80% | 23.55% |
| Peak sampled RAM | 362.2 MiB | 345.0 MiB |
| Analyzed frames | 401 | 401 |

The same two zebra exits and the Oregon bear exit matched. The roe deer and
infrared Andean bear remained missed. The Phase 2 run reported zero expired
selections and no inter-analysis gap longer than 0.5 seconds within a capture
generation. The small timing and usage differences are observed differences
from one replay pair. Sustained savings need repeated runs.

- [Baseline crossing output](../outputs/engineering-audit-20261213/baseline/summary.json)
- [Phase 2 crossing output](../outputs/engineering-phase2-20261213/crossings/summary.json)
- [Opt-in short-exit comparison](../outputs/engineering-phase2-20261213/short-exit/summary.json).
  On the two-clip zebra/IR subset this matched the two zebra exits, missed the
  infrared bear, and added no unmatched alarms. The subset provides no evidence
  for enabling the option by default.

## Diagnostics and load checks

| Local Mac check | CPU | Peak sampled RAM | Analysis FPS |
| --- | ---: | ---: | ---: |
| 10-second bear replay diagnostics, baseline | 25.40% | 293.44 MiB | 3.04 |
| 10-second bear replay diagnostics, Phase 2 | 25.13% | 288.22 MiB | 3.00 |
| One supervised replay worker, about 10 s | 23.18% | 307.22 MiB | 3.00 |
| Two supervised replay workers, about 10 s | 23.52% and 23.72% | 309.27 and 307.44 MiB | 3.06 per worker |
| Empty/mixed playlist smoke test, 15 s | 26.50% | 315.44 MiB | 3.04 |

Both 10-second diagnostics runs had zero selected-frame discards. The
two-worker figures are per process. Individual peak RSS values can occur at
different times. They do not establish a synchronized aggregate memory peak
or a host capacity limit. The short soak had zero alerts during about 6.8 s of
verified empty replay and one unscored alert in mixed footage.

- [Phase 2 diagnostics](../outputs/engineering-phase2-20261213/diagnostics/diagnostics.json)
- [One-feed report](../outputs/engineering-phase2-20261213/feed-single/0ca7f6a6b48e/replay-1/summary.json)
- [Two-feed reports](../outputs/engineering-phase2-20261213/feed-dual/b6533750e3e0)
- [Soak smoke report](../outputs/engineering-phase2-20261213/soak/626436b69ec0/summary.json)

## Promotion and field gates

- Deer and infrared model promotion requires completed labels and longer
  held-out recordings. The compact deployment model is still COCO.
- Shared-session inference and a multi-feed dashboard require capacity and
  isolation evidence from the target PC. Current concurrent operation is
  available through the supervised headless runner and its optional feed cap.
- The new byte cap covers the optional per-run timeline. Automatic retirement
  of event JPEGs and offline videos needs a protected-run/download policy.
  Use the read-only storage inventory to size that policy.
- The old Windows PC has not been measured in this workspace. Run 15–60 minute
  camera sessions there for sustained CPU/RAM, frame gaps, and field alerts.
