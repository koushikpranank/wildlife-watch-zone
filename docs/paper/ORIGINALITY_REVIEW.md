# Originality review of the attached Wildlife Watch Zone manuscript

## Findings

One exact eight-token match appeared in Section II.A, **Camera-Trap Recognition and Site Transfer**, between the attached manuscript and the cited PNAS article by Norouzzadeh et al. The sentence already credited the study. I rewrote the description to say what the researchers measured and retained the citation. The comparison found no other passages at the chosen threshold. [Norouzzadeh et al., PNAS](https://www.pnas.org/doi/10.1073/pnas.1719367115)

| Corpus | Attached DOCX | Revised manuscript |
| --- | ---: | ---: |
| Supplied FAMS-Net manuscript source | 0 | 0 |
| Eleven Wildlife Watch Zone documents | 0 | 0 |
| Five public research or dataset excerpts | 1 | 0 |

The numbers count exact shared passages of eight or more normalized tokens. Three public web searches using short passages from the revised introduction, abstract, and future work returned no exact matches in the displayed results.

## Editorial changes

- The abstract and introduction open with the problem a camera operator faces when an animal disappears near the fence.
- The methods explain how a camera frame becomes a recorded exit and define the scoring rules in the order the scorer applies them.
- The results describe what changed in each replay. The discussion and conclusion use the observed misses, alerts, and CPU and memory figures to explain the trade-offs.
- The two-column layout, placeholder author block, six figures, three tables, and 22 references were retained. The earlier removal of Index Terms was retained. All numeric values in the dataset, experimental setup, results, and limitations sections were verified against the attached version.

The style pass used Wikipedia's discussion of repetitive phrasing, vague emphasis, and unsupported summaries as an editing reference. [Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)

## Scope

The checker compares the abstract, body, algorithm text, and captions after removing case, punctuation, links, and numbered citations. It covered 52 text blocks in each version, with 3,383 normalized tokens in the attachment and 3,177 in the revision. The title, author lines, headings, table cells, and bibliography were excluded.

The public comparison used available excerpts from PNAS, arXiv, LILA BC, and Zenodo. The project corpus included the README, project guide, crossing study, compressed infrared replay, fresh night and cattle validation, night model pilot, marked detail report, explainable surveillance guide, model switch gate, data collection guide, and operations guide. The result is a text-overlap check limited to this corpus and the displayed search results. It provides no Turnitin or iThenticate score and cannot detect all copied ideas or paraphrases.

Public sources checked: [Camera-trap recognition](https://www.pnas.org/doi/10.1073/pnas.1719367115), [Recognition in Terra Incognita](https://arxiv.org/abs/1807.04975), [Microsoft COCO](https://arxiv.org/abs/1405.0312), [ENA24-detection](https://lila.science/datasets/ena24detection), and [MegaDetector weights](https://zenodo.org/records/15398270). The image credits remain beside Fig. 3 and in the [image manifest](paper/data/image-credits.json).

The local comparison can be repeated with `python -m paper.check_overlap SOURCE_FILE ...` from the paper source directory.
