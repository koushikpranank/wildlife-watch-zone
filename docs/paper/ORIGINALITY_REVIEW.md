# Wildlife Watch Zone source-overlap review

## Review result

The revised paper was checked against the supplied FAMS-Net manuscript source and 11 Wildlife Watch Zone documentation files. The comparison normalized case, punctuation, URLs, and numeric reference markers. It then searched the manuscript's abstract, body, algorithm steps, and figure and table captions for exact sequences of eight or more tokens shared with those sources. The bibliography, title, headings, and table cells were excluded. The final comparison covered 3,383 normalized tokens in 52 manuscript blocks.

| Check | Result |
| --- | --- |
| Supplied FAMS-Net manuscript source | No sequence of eight or more tokens shared with the checked prose before or after revision |
| Project documentation, initial wording | Six source-and-span matches across the checked files, with a longest sequence of 12 tokens |
| Project documentation, revised wording | Zero source-and-span matches at the same threshold |
| Four exact-phrase spot searches | No exact source match in the returned pages |
| Figure 3 rights and credit | All four panels identify their original recording, contributor, and license or public-domain status. |

## Changes made

The initial overlaps concerned the missed crossings, cattle control, worker memory, hardware, and timestamp descriptions. Those passages were revised from the replay evidence. The measured values, animal names, and source citations were retained. The paper distinguishes benchmark events, sparse box matching, and presence alerts. The original IEEE base article remains cited by its DOI. [Reddy et al., IEEE Access](https://doi.org/10.1109/ACCESS.2024.3406585)

## Review scope

This report records a local text comparison, a limited public-web spot check, and a source-credit review. It does not provide an iThenticate or Turnitin score, or cover publishers' private indexes, undetected paraphrase, translations, or all publications. The source corpus comprised the FAMS-Net `content.py` file, the root `README.md`, and the project guide, crossing study, compressed infrared replay, fresh night/cattle validation, night model pilot, marked detail report, explainable surveillance guide, model switch gate, data collection guide, and operations guide in `docs/`.

Run `python -m paper.check_overlap SOURCE_FILE ...` from the paper source directory to repeat the local comparison. Image-level attribution is documented in [the image manifest](paper/data/image-credits.json) and beside the figure in both formats.
