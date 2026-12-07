# SRL Research Hub

The research group's work on **transfer learning in statistical relational learning
(SRL)** at COPPE/UFRJ, gathered in one place: from TreeBoostler (2020) to multi-mapping
transfer with the Generalized Focal Loss (2026). It explains each work, keeps the datasets
and mappings they share, points to their code and lists what is still open, so that
future members of the group can build on it.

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

The group has worked on both families of methods. **Model-based** transfer learns a
model on the source, translates it and revises it on the target (TreeBoostler,
TransBoostler). **Instance-based** transfer translates the source facts themselves and
decides how much each one should count when training on the target (UTIL-BRDN,
multi-mapping transfer). A third question is which source domain to transfer from
(SMART-TL). See [the group's work](works/README.md).

## Where to start

| If you want to... | Read |
| --- | --- |
| understand each work of the group and how they connect | [works/README.md](works/README.md) |
| get oriented in the area | [ONBOARDING.md](ONBOARDING.md) |
| find a dataset, its folds and its caveats | [datasets/README.md](datasets/README.md) |
| find the vocabulary mappings between datasets | [mappings/README.md](mappings/README.md) |
| find the code of each work | [repositories.md](repositories.md) |
| find what to read | [literature/reading-list.md](literature/reading-list.md) |
| pick a research question | [open-problems.md](open-problems.md) |
| add something to this hub | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Maintenance

Owner: TODO (name). Review links and statuses once per semester.
