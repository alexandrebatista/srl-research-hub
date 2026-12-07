# The group's work

Transfer learning for boosted relational dependency networks (RDN-Boost), developed at
COPPE/UFRJ under the supervision of Gerson Zaverucha, with Aline Paes and Daniel Sadoc
Menasché. Each work builds on the ones before it.

| Year | Work | Author | Question it answers |
| --- | --- | --- | --- |
| 2020 | [TreeBoostler](treeboostler.md) | Rodrigo Azevedo Santos | How to reuse a model learned in another domain? |
| 2021–2024 | [TransBoostler](transboostler.md) | Thais Luca | How to choose the predicate mapping by meaning? |
| 2024 | [UTIL-BRDN](util-brdn.md) | Cainã Figueiredo Pereira | How to reuse the source data instead of the source model? |
| 2026 | [Multi-mapping transfer with the GFL](multi-mapping-gfl.md) | Alexandre Silva | How to use several mappings at once without flooding the target? |
| 2026 | [SMART-TL](smart-tl.md) | Thais Luca | Which source domain should we transfer from? |

## How they connect

- **TreeBoostler** sets the frame the others reuse: legal vocabulary mappings between a
  source and a target domain, and RDN-Boost as the learner.
- **TransBoostler** keeps TreeBoostler's map-then-revise pipeline and replaces how the
  mapping is found: by similarity of the predicates' names in pre-trained word embeddings.
- **UTIL-BRDN** changes what is transferred: the source instances, translated by a legal
  mapping, weighted by α-fairness utilities, instead of a source model.
- **Multi-mapping transfer with the GFL** extends UTIL-BRDN from one mapping at a time to
  several mappings at once, with a target-guided selector and the Generalized Focal Loss.
- **SMART-TL** works one step earlier: it ranks candidate source domains before any
  transfer, and is evaluated with TreeBoostler and TransBoostler.

All of them use the same family of benchmarks (IMDB, Cora, UW-CSE, Twitter, Yeast, NELL)
and AUC-PR on the target domain.
