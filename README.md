# SRL Research Hub

The research group's work on **transfer learning in statistical relational learning
(SRL)** at COPPE/UFRJ, gathered in one place: from TreeBoostler (2019) to utility-driven
multi-mapping transfer (2026). It explains each work, keeps the datasets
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
model on the source, translates it and revises it on the target (Santos et al. 2020,
TreeBoostler; Luca et al. 2021–2024, TransBoostler). **Instance-based** transfer
translates the source facts themselves and decides how much each one should count when
training on the target (Pereira 2024, UTIL-BRDN; Silva 2026). A third question is which
source domain to transfer from (Luca 2026, SMART-TL). See [the group's work](works/README.md).

The two families were evaluated under different experimental setups, so their published
numbers cannot be compared directly: see
[Comparing results across works](works/README.md#comparing-results-across-works). The
[shared experiment protocol](protocol.md) defines how the hub runs them all under
one setup.

## Where to start

| If you want to... | Read |
| --- | --- |
| understand each work of the group and how they connect | [works/README.md](works/README.md) |
| get oriented in the area | [ONBOARDING.md](ONBOARDING.md) |
| find a dataset, its folds and its caveats | [datasets/README.md](datasets/README.md) |
| see where the raw data comes from and how the folds were built | [datasets/raw/README.md](datasets/raw/README.md) |
| find the vocabulary mappings between datasets | [mappings/README.md](mappings/README.md) |
| run the methods from Python | [The srltransfer library](#the-srltransfer-library) |
| compare methods under one setup | [protocol.md](protocol.md), with the results in [experiments/comparison.md](experiments/comparison.md) |
| find the code of each work | [repositories.md](repositories.md) |
| find what to read | [literature/reading-list.md](literature/reading-list.md) |
| pick a research question | [open-problems.md](open-problems.md) |
| add something to this hub | [CONTRIBUTING.md](CONTRIBUTING.md) |

## The srltransfer library

The group's methods are being reimplemented in one Python package, `srltransfer`
(`src/srltransfer/`), on one data format, so that they can be run and compared under the
same setup. It holds the shared core, UTIL-BRDN, the multi-mapping GFL of Silva (2026),
TreeBoostler, TransBoostler and SMART-TL.

| Module | What it does |
| --- | --- |
| `data` | `load_fold("imdb", 0)` reads a fold of [datasets/](datasets/README.md); `with_recursion` adds the `recursion_<target>` facts and modes used for twitter, yeast and NELL |
| `raw` | `build_folds("imdb")` rebuilds the folds from the [raw files](datasets/raw/README.md) |
| `mapping` | `load_mappings("imdb", "cora")` reads [mappings/](mappings/README.md); `Mapping.translate_fold` turns a source fold into target-vocabulary training data, as in Pereira (2024) |
| `engine` | `RDNBoost` trains RDN-B on a target fold, optionally with weighted source examples, and evaluates it |
| `gfl` | `gfl_multi_mapping("yeast", load_mappings("twitter", "yeast"), gamma=0.2)` runs the multi-mapping transfer of Silva (2026): score each translated source example with a target scorer, keep the top-β over all mappings, train on the target fold plus the kept examples |
| `treeboostler` | `treeboostler("imdb", "uwcse")` runs TreeBoostler (Santos et al., 2020): learn trees on the source, map and relearn them on each target fold, revise once, test on the other folds |
| `transboostler` | `transboostler("imdb", "uwcse")` runs TransBoostler (Luca et al., 2021–2024): TreeBoostler's pipeline, with each source predicate mapped to the target predicate whose name is closest in fastText word vectors, stored in [embeddings/](embeddings/README.md); `map_predicates` gives the mapping alone |
| `smarttl` | `smart_tl("uwcse", ["imdb", "cora"])` ranks candidate sources for a target by SMART-TL (Luca, 2026): KL divergence between each source's RDN-B probabilities and the target's Naive Bayes probabilities on propositionalized bottom clauses, lowest first |
| `utilbrdn` | `util_brdn("cora", mapping, source_alpha=0.3, target_alpha=1, alpha_from_tree=3)` runs UTIL-BRDN (Pereira, 2024) under its protocol: train on each target fold, test on the others |

```python
from srltransfer import RDNBoost, load_fold, load_mappings

target = load_fold("cora", 0)
source = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")
model = RDNBoost(n_trees=10).fit(target, source=source)   # each source example weighs 1
print(model.evaluate(load_fold("cora", 1)).auc_pr)
```

Install it from a clone (it reads `datasets/` and `mappings/` from there) with Python
3.10+ and Java 11+, then run the tests:

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
```

```bash
.venv/bin/pytest
```

To run it on an HTCondor cluster, with no root access or a different Python, see
[cluster/README.md](cluster/README.md).

The engines are three BoostSRL builds kept in `src/srltransfer/jars/` (see its
[README](src/srltransfer/jars/README.md)): one for the instance-based methods, one with
the transfer and revision options of Santos (2019), for TreeBoostler, and Luca's port of
those options, which applies a given mapping, for TransBoostler. The code is under
GPL-3.0, as is BoostSRL.

## Maintenance

Owner: Alexandre Silva ([@alexandrebatista](https://github.com/alexandrebatista)). Review links and statuses once per semester.
