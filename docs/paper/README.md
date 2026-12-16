# Wildlife Watch Zone manuscript source

The PDF and Word builders adapt the supplied IEEE Access–style Python template. Both use the same text, exhibit data, and section order. The PDF retains the template's Letter page, full-width title and abstract, two-column body, navy headings, and Times fonts. The Word version has editable text and tables, a continuous two-column section, and clickable citation and image-credit links. The dataset section follows the reference paper's sample-image layout.

The manuscript describes source revision `4a691e37ccad94569d7eb9cec94cee9ce302955e`. The research compares three distinct outcomes: matched exits, wildlife presence alerts, and matched reference boxes. The comparison reports on short Mac replays. Long-run Windows and CCTV figures are open.

Download the revised manuscript as a [PDF](manuscript/Wildlife_Watch_Zone_IEEE_Access.pdf) or an [editable Word document](manuscript/Wildlife_Watch_Zone_IEEE_Access.docx). The [originality report](ORIGINALITY_REVIEW.md) records the comparison and its scope.

## Formatted manuscript

The [LaTeX source](../../paper/manuscript.tex) and its [compiled PDF](../../paper/manuscript.pdf) describe the site-disjoint protocol and report the operating-point and tracker checks as pilot results. Held-out and native Windows CCTV measurements are pending. [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) records the inputs and benchmark commands. To build the LaTeX version, run these commands from the repository root with Tectonic and this directory's Python dependencies.

```sh
(cd docs/paper && python -m paper.make_figures)
(cd paper && tectonic manuscript.tex)
```

## Build

From this directory, use Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python -m paper.make_figures
python -m paper.build_pdf
python -m paper.build_docx
```

Both files are written to `dist/` by default. Pass `--output-dir PATH` to either builder to choose another destination. The figures are generated from the bundled measurements, drawings, and four credited frame excerpts. If needed, install Arial or DejaVu Sans before regenerating the figures. Update `AUTHORS` and `AFFIL` in `paper/content.py` after the research team confirms the submission metadata.

## Evidence and reproduction

- `paper/data/crossing-references.json` and `paper/data/control-references.json` are the study manifests from the pinned revision, including the original media URLs, licenses, frame hashes, and manual labels.
- `paper/data/metrics.json` records the measurements used in the paired five-recording and seven-clip comparisons. The seven-clip runs include a degraded copy of an existing crossing. The data file includes per-session metrics for that comparison.
- The pin's [crossing-study instructions](https://github.com/koushikpranank/wildlife-watch-zone/blob/4a691e37ccad94569d7eb9cec94cee9ce302955e/docs/CROSSING_STUDY.md) document the replay evaluator. The [compressed infrared report](https://github.com/koushikpranank/wildlife-watch-zone/blob/4a691e37ccad94569d7eb9cec94cee9ce302955e/docs/COMPRESSED_IR_REPLAY.md) records the original and control manifest commands plus the ONNX export details. The [night and cattle validation report](https://github.com/koushikpranank/wildlife-watch-zone/blob/4a691e37ccad94569d7eb9cec94cee9ce302955e/docs/FRESH_NIGHT_CATTLE_VALIDATION.md) covers the separate 832-pixel experiment.
- Before redistributing recordings or trained weights, review the terms linked in each original dataset or media record. The package contains original diagrams, numerical results, reference annotations, and four licensed frame excerpts.

## Figure 3 image credits

Each panel is a single proportionally resized frame from a prepared evaluation recording. File paths, time offsets, the original links, and prepared-file SHA-256 values are recorded in [the image manifest](paper/data/image-credits.json). The frames illustrate benchmark conditions. The colored panels show the full view at the selected timestamp.

| Panel | Recording and credit | Reuse terms |
| --- | --- | --- |
| (a) 1.20 s | [Nairobi zebras, Masum-al-Hasan Rocky](https://commons.wikimedia.org/wiki/File:Zebra_at_Nairobi_National_Park.webm) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| (b) 2.80 s | [Vitosha roe deer, Neli St Ivanova / Balkani Wildlife Society](https://commons.wikimedia.org/wiki/File:Capreolus_capreolus-roe_deer-Bulgaria-female-4_VP8.webm) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| (c) 5.00 s | [Infrared badgers, courtesy of Balkani Wildlife Society](https://commons.wikimedia.org/wiki/File:Badger_family_with_3_cubs_in_Bulgaria.webm) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| (d) 0.80 s | [Cattle near Wendell, Idaho, Kirsten Strough / USDA](https://commons.wikimedia.org/wiki/File:Animals_(20220522-FPAC-KLS-0005).webm) | U.S. public domain |

The adapted zebra and roe deer panels are distributed under their source's CC BY-SA 4.0 terms. The adapted badger panel retains its CC BY 4.0 attribution. The same credits apply to the panels wherever embedded. The Andean bear is discussed and scored in the paper, and its source clip is linked in the evaluation manifest.

## Originality review

The [source-overlap report](ORIGINALITY_REVIEW.md) records the reviewed corpus, flagged wording, and check limitations. From the source directory, run `python -m paper.check_overlap SOURCE_FILE ...` to compare the manuscript prose with readable local files.

## Before submission

1. Confirm author names, affiliations, corresponding contact, and any disclosures.
2. Select an IEEE venue and review its official template, anonymity rules, and page limit.
3. Record and label full day and infrared sessions from new camera sites. A controlled run on the intended Windows PC with an authorized CCTV stream would establish sustained CPU, peak memory, frame drops, event delay, missed exits, and false alerts per camera-hour. Field and target-device values are open in the manuscript.
4. The original Reddy et al. base-paper PDF was unavailable at the earlier supplied path. The manuscript references the published DOI record. Check the full text if the venue requires a detailed feature-by-feature comparison.
