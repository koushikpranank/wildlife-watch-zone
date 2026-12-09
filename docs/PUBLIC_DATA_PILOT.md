# Previously measured public-data pilot

The training pilot used 120 Open Images stills and three annotated video frames.
The fine-tuned checkpoint covered cattle, sheep, and people. In 36 held-out
stills the pretrained YOLOv8n correctly found 22 of 35 cattle, versus 20 of
35 for the tuned checkpoint at the 0.45 detection threshold. At the 0.60
confirmation threshold, people detected were 16 of 28 for the pretrained
weights and 13 of 28 for the tuned weights. These results motivated retaining
the pretrained model and collecting target-camera data.

This pilot does not characterize nighttime video or wildlife intrusion events.
The source, selection seed, and repeatable dataset preparation are documented
in [the research plan](../LIVE_VIDEO_RESEARCH_PLAN.md) and the
[dataset preparation script](../scripts/prepare_research_pilot.py). The full
local report, sample video, and checkpoints are generated research artifacts
saved under `outputs/research-pilot/`. [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)
