# Contributing

Use Python 3.11 or 3.12 in a virtual environment for local development. Install
the dependencies in `requirements.txt` and use `config.yaml` as the starting
configuration. The automated checks use Python 3.12.

```bash
python -m compileall -q src app scripts tests
python tests/test_offline.py
python -m unittest discover -s tests
```

Run a paced recording with `scripts/run_live.py` when changing the live worker.
For stream lifecycle changes, check startup without video, receipt of frames,
producer loss, reconnect, and shutdown. For decision changes, check a positive
wildlife clip, a livestock-only clip, the watch-zone boundary, and event
deduplication. Keep related behavior changes and their tests in the same commit.

Use a branch and pull request for future changes. Include what changed, how it
was verified, and any effect on model labels, latency, or event counts. For
research changes, record the dataset split, model version, input resolution,
CPU/runtime, and confidence threshold. Hold out complete camera sessions.

Keep camera URLs, raw footage, third-party datasets, model weights, and event
evidence out of commits. Share datasets via a permitted source manifest. See
[the implementation guide](docs/IMPLEMENTATION.md) for the requirement map.
