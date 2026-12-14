# Model switch gate: interim validation

**Decision:** keep the COCO YOLOv8n model active. The fine-tuned bear/deer
candidate has not passed the validation needed for a switch.

## Evidence available

The existing five-session crossing set covers 132.96 seconds across Nairobi,
Bulgaria, Peru and Oregon. It is hand labeled and includes infrared, distant
animals, overlapping subjects and empty tails, but it is still a small pilot.
The COCO baseline caught 3/5 exits, had 2 identity switches, and recorded zero
unmatched alarms over 0.0369 camera-hours. The adaptive COCO-plus-specialist
variant caught 4/5 exits with 3 identity switches and zero unmatched alarms in
the same brief set. These zero false-alarm counts are not reliable field-rate
estimates.

The separate night/cattle validation used 21 cattle-only clips (190.8 seconds),
one five-second infrared deer sequence, and one eight-second infrared bear
clip. With the candidate's adaptive settings it raised no wildlife alerts on
the cattle clips and raised bear and deer presence alerts. Deer box matching
was only 3/14, with one identity switch. The COCO-only run missed both bear and
deer. This is useful evidence for the tradeoff, but it does not test complete
animal boundary crossings.

## New public media review

These clips were downloaded and visually reviewed while looking for another
fixed-camera crossing session:

| Clip | Site and conditions | Review result | Source and license |
| --- | --- | --- | --- |
| Coyote Scent Marking, Feb. 2022 | Richland County, South Carolina; infrared trail camera; 38.22 s | Animal movement is visible, but this review did not produce a verified, hand-labeled boundary-crossing session. Not included in scored metrics. | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Coyote_Scent_Marking,_Feb._2022.webm), CC BY 3.0 |
| Trail Camera | National Elk Refuge, USA; fixed camera; 10.01 s | Elk remain in the scene; no boundary exit is visible. Not a crossing test. | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Trail_Camera.webm), public domain (USFWS) |
| Metskitsed autoteel | Kõrvemaa, Estonia; moving dash camera; 8.31 s | Deer is only briefly visible and the camera moves, so a fixed fence cannot be labeled reliably. Excluded. | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Metskitsed_autoteel.webm), CC0 |
| Roadkill | Site not established; night road footage; 8.51 s | Too dark to verify an animal path or crossing. Excluded. | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Roadkill.webm), CC BY-SA 3.0 |
| Elephants crossing road | Nagarhole, India; road video; 39.77 s | Downloaded video content shows an empty road, not the described crossing. Excluded. | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Elephants_crossing_road.webm), CC0 |

The reviewed files are in the local ignored directory
`outputs/additional-crossings/media/`. They are not added to the scored manifest.
The main evidence gap remains several complete, hand-labeled sessions from
additional fixed-camera sites.

## 15-minute Mac soak

The same **Low power** profile, 3 FPS analysis target, and playlist were used
for each run. The playlist contained a 3.96-second reviewed empty segment from
the Vitosha recording and the 38.22-second South Carolina IR clip. The worker
repeated the playlist for 900 seconds on an Apple M4 Pro Mac with 24 GB RAM.
These figures are not an old-Windows-PC measurement.

| Configuration | Mean CPU (one core) | Peak worker RSS | Observed analysis FPS | Selected-frame drops | Capture interruptions | Alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO YOLOv8n | 28.07% | 224.02 MiB | 2.964 | 4 (0.15%) | 0 | 0 |
| Fine-tuned candidate alone | 26.94% | 220.41 MiB | 2.977 | 1 (0.04%) | 0 | 0 |
| COCO + adaptive 832-pixel specialist | 32.80% | 289.94 MiB | 2.967 | 2 (0.07%) | 0 | 43 |

The candidate-alone row is a detector-only throughput check. In the combined
run, the specialist added 4.73 percentage points of one-core CPU and 65.92 MiB
of peak RSS over COCO alone. Both configurations stayed near the 3 FPS target
with no read interruptions. The combined run produced 43 alerts on the coyote
segment; they are unscored because that clip has not been annotated. Neither
the alert counts nor throughput establish animal recall. The empty segment
covered only 87.12 seconds, so the zero empty-scene alerts are not a dependable
field false-alarm rate.

## Required before changing the active model

1. Collect complete day and night sessions from multiple additional fixed
   camera sites, including empty periods, cattle, wildlife, distant animals,
   overlap and occlusion.
2. Hand-label each animal's boxes and persistent track ID, plus the first exit
   time. Hold out whole sites, not frames from the same recordings.
3. Run COCO and the combined candidate on identical full sessions. Report
   missed exits, false alarms per camera-hour, ID switches, alert delay, frame
   drops, CPU and peak RSS.
4. Repeat the crossing and 15–60 minute empty/mixed soak on the intended old
   Windows PC, recording its CPU, RAM, OS, camera resolution/FPS and decode
   backend. This device is not connected to the current workspace.
5. Switch only after the combined candidate improves held-out exit performance
   without unacceptable false alerts, tracking errors or resource use on that
   Windows device. Keep COCO active until those results are available.

## Reproduction artifacts

- [Current model and night/cattle evidence](FRESH_NIGHT_CATTLE_VALIDATION.md)
- [Existing five-session crossing benchmark](CROSSING_STUDY.md)
- COCO soak: `../outputs/additional-crossings/soak/coco/ed25c6005a28/summary.json`
- Candidate-only soak: `../outputs/additional-crossings/soak/candidate/fa140599e03c/summary.json`
- Combined candidate soak: `../outputs/additional-crossings/soak/combined/e51b71d2b850/summary.json`
- Soak runner: `../scripts/soak_test.py`

To repeat the same local replay soak, run `scripts/soak_test.py` with the same
empty and mixed media, `--minutes 15 --interval 5 --profile "Low power"`, and
the corresponding configuration in `outputs/additional-crossings/soak/`.
For Windows acceptance, copy the project and media to the target PC and repeat
the test there; do not treat these Mac numbers as a Windows result.
