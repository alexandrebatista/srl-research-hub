# Repositories

Code for relational learning and transfer, grouped by what it is for. "Last push" is
the month of the latest commit, checked on 2026-12-07.

## Transfer learning for boosted RDNs

| Name | What it does | Last push |
| --- | --- | --- |
| [UTIL-BRDN](https://github.com/cainafigueiredo/util-brdn) | Instance-based transfer: maps source examples into the target and weights them with α-fairness utilities (Pereira, 2024/2025). | 2024-11 |
| [mestrado](https://github.com/alexandrebatista/mestrado) | Extends UTIL-BRDN to several mappings at once, with a target-guided selector and the Generalized Focal Loss. Known issues are listed in its README. | 2026-11 |
| [TreeBoostler](https://github.com/MeLLL-UFF/TreeBoostler) | Model-based transfer: maps the source trees to the target vocabulary, then revises them with target data (Santos et al., 2020). | 2020-09 |
| [TransBoostler](https://github.com/MeLLL-UFF/TransBoostler) | Model-based transfer that chooses predicate mappings by word-embedding similarity (Luca et al., 2024). The public code may be behind the paper. | 2026-01 |

## Learning engines

| Name | What it does | Last push |
| --- | --- | --- |
| [BoostSRL](https://github.com/starling-lab/BoostSRL) | Java engine for gradient-boosted SRL models: RDN-Boost, MLN-Boost and relational regression. | 2023-09 |
| [BoostSRL-Lite](https://github.com/starling-lab/BoostSRL-Lite) | A slimmer BoostSRL code base. | 2019-08 |
| [srlearn](https://github.com/srlearn/srlearn) | Python wrapper around BoostSRL with a scikit-learn style interface. | 2022-11 |

## Datasets

| Name | What it does | Last push |
| --- | --- | --- |
| [srlearn/datasets](https://github.com/srlearn/datasets) | Public relational benchmarks in BoostSRL format (MIT license). See [datasets](datasets/README.md#other-benchmarks). | 2022-11 |
| [relational-datasets](https://github.com/srlearn/relational-datasets) | Python package that downloads and loads those benchmarks by name, version and fold. | 2022-11 |

## Probabilistic logic and other SRL systems

| Name | What it does | Last push |
| --- | --- | --- |
| [ProbLog](https://github.com/ML-KULeuven/problog) | Probabilistic logic programming language. | 2026-11 |
| [DeepProbLog](https://github.com/ML-KULeuven/deepproblog) | ProbLog with neural predicates. | 2026-09 |
| [cplint](https://github.com/friguzzi/cplint) | Reasoning and learning with probabilistic logic programs (SWI-Prolog). | 2026-08 |
| [PSL](https://github.com/linqs/psl) | Probabilistic soft logic: hinge-loss Markov random fields. | 2024-06 |
| [Tuffy](https://github.com/HazyResearch/tuffy) | Markov logic network solver. Unmaintained. | 2014-11 |
| [ProPPR](https://github.com/TeamCohen/ProPPR) | Inference over local groundings of first-order programs. Unmaintained. | 2017-11 |
| [Popper](https://github.com/logic-and-learning-lab/Popper) | Inductive logic programming by learning from failures. | 2026-12 |

## Related methods

| Name | What it does | Last push |
| --- | --- | --- |
| [PyKEEN](https://github.com/pykeen/pykeen) | Knowledge graph embeddings, an alternative view of relational data. | 2026-12 |
| [Robust-GBDT](https://github.com/Luojiaqimath/Robust-GBDT) | Robust focal loss for gradient-boosted trees; the same formula as the GFL (arXiv 2310.05067, link unverified). | 2024-06 |

## Forks and local work

- [alexandrebatista/srlearn](https://github.com/alexandrebatista/srlearn): the srlearn used by
  `mestrado`. Forked from [cainafigueiredo/srlearn](https://github.com/cainafigueiredo/srlearn)
  (the UTIL-BRDN fork), itself a fork of srlearn.
- GFL loss experiments on non-relational data: not published. See
  [open problems](open-problems.md#gfl-outside-relational-data).
