# SRL Research Hub

Starting point for the group's research on **transfer learning in statistical relational
learning (SRL)**: boosted relational dependency networks (RDN-Boost), vocabulary mappings,
instance-based transfer and utility-driven losses.

This repository holds the shared relational datasets and points to the code. It
records what is already known, so that work in this area does not start from scratch.

## What this is about

**Statistical relational learning (SRL)** learns from data made of objects and the
relations between them, written as logical facts. In a movie database, for example,
`workedunder(eddie, soderbergh)` says that one person worked under another, and
`genre(soderbergh, thriller)` describes a director. A model learns rules over these facts
to predict a target relation, such as who worked under whom.

**Transfer learning** asks whether data from a related source domain can improve a model
for a target domain, which matters most when the target has few labelled examples. The
benchmarks here simulate that case by training on a single fold. The obstacle is that
two domains do not share a vocabulary: a movie database talks about people and genres, a
citation database about venues and words. A **vocabulary mapping** translates one into
the other, predicate by predicate and type by type. A pair of domains can admit several
valid mappings (the hub stores five per pair), and choosing or combining them is part of
the problem.

Two families of methods exist. **Model-based** transfer learns a model on the source,
translates it and revises it on the target. **Instance-based** transfer translates the
source facts themselves and decides how much each one should count when training on the
target.

This hub collects what is needed to work on these questions: benchmark datasets in a
common format, the mappings between them, the code of published methods, a reading list
and the problems still open.

## Where to start

| If you want to...                                   | Read                                         |
| --------------------------------------------------- | -------------------------------------------- |
| get oriented in the area                              | [ONBOARDING.md](ONBOARDING.md)               |
| find a dataset, its folds and its caveats           | [datasets/README.md](datasets/README.md)     |
| find the vocabulary mappings between datasets      | [mappings/README.md](mappings/README.md)     |
| find code and tools                    | [repositories.md](repositories.md)           |
| find what to read                                   | [literature/reading-list.md](literature/reading-list.md) |
| see past theses and dissertations of the group      | [theses/README.md](theses/README.md)         |
| pick a research question                            | [open-problems.md](open-problems.md)         |
| add something to this hub                           | [CONTRIBUTING.md](CONTRIBUTING.md)           |

## Research lines

- **Relational transfer, model-based:** map and revise a source model (TreeBoostler,
  TransBoostler).
- **Relational transfer, instance-based:** map source instances and weight them
  (UTIL-BRDN, multi-mapping GFL transfer).
- **Losses for imbalanced and noisy data:** α-fairness utilities, focal loss and the
  Generalized Focal Loss (GFL), also outside relational data.
- **Learning relational models:** boosted relational dependency networks, Markov logic,
  probabilistic logic programming and inductive logic programming.

## Maintenance

Owner: TODO (name). Review links and statuses once per semester.
