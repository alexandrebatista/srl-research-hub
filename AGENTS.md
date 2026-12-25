# Guide for AI agents

This repository is documentation. Read only the file that answers the question.

## Where to look

| Question | File |
| --- | --- |
| Overview of the research line | `README.md` |
| List of works, how they connect, comparing their results | `works/README.md` |
| One work's method, setup and future work | `works/<method>.md`: `treeboostler`, `transboostler`, `util-brdn`, `smart-tl`, `multi-mapping-gfl` |
| Open problems and future work, grouped by work | `open-problems.md` |
| Code: libraries and the group's forks | `repositories.md` |
| Vocabulary mappings between domains | `mappings/README.md` (prose), `mappings/mappings.json` (data) |
| Datasets: domains, predicates, folds, caveats | `datasets/README.md` |
| Raw data: sources, checksums, how the folds were built | `datasets/raw/README.md` |
| The `srltransfer` Python library: modules and usage | `README.md` (section The srltransfer library), then `src/srltransfer/*.py` |
| The engine jars: source commits and how to rebuild them | `src/srltransfer/jars/README.md` |
| The word vectors TransBoostler maps with, and how to rebuild them | `embeddings/README.md` |
| Running the library on an HTCondor cluster | `cluster/README.md` |
| The shared experiment protocol: pairs, folds, negatives, metrics, open decisions | `protocol.md` |
| Results of every method under the shared protocol | `experiments/comparison.md` (prose), `experiments/comparison.csv` (one line per run) |
| Measurements of the protocol's open questions, run as cluster jobs | `experiments/README.md` |
| References (BibTeX) | `literature/references.bib` |
| How to contribute or onboard | `CONTRIBUTING.md`, `ONBOARDING.md` |

## Do not read

- `datasets/**/*.pl`, `datasets/raw/`: about 15 MB of Prolog facts, `.db` and `.csv`
  files. Read `datasets/README.md` and `datasets/raw/README.md` instead, or use `head` and
  `wc -l` if you need the data itself.
- `index.html`: it only renders the Markdown files above on the website.
- `src/srltransfer/jars/*.jar`, `.venv/`: binaries and the local environment.
- `embeddings/fasttext-wiki-en.json`: 180 KB of word vectors. Read `embeddings/README.md`
  instead.

Search with `grep -r --exclude-dir={datasets,.venv,.git} --exclude={index.html,*.jar,fasttext-wiki-en.json} <term> .`

Run the library's tests with `.venv/bin/pytest` (setup in `README.md`).

## Conventions

- Works are cited by author and year, plus the method name when the work has one:
  Santos (2019) / Santos et al. (2020), TreeBoostler; Luca et al. (2021–2024),
  TransBoostler; Pereira (2024), UTIL-BRDN; Silva (2026); Luca (2026), SMART-TL.
  Grep for these strings to find everything about one work.
- Each work page links its source PDF (thesis or dissertation) at the top.
- Model-based and instance-based works use different experimental setups, so their
  numbers are not directly comparable (see `works/README.md`).
