# The group's work

Transfer learning for boosted relational dependency networks (RDN-Boost), developed at
COPPE/UFRJ under the supervision of Gerson Zaverucha, with Aline Paes and Daniel Sadoc
Menasché. Each work builds on the ones before it.

| Year | Work | Method | Author | Question it answers |
| --- | --- | --- | --- | --- |
| 2019–2020 | [Transfer learning by mapping and revising boosted relational dependency networks](treeboostler.md) | TreeBoostler | Rodrigo Azevedo Santos | How to reuse a model learned in another domain? |
| 2021–2024 | [Word embeddings-based transfer learning for boosted relational dependency networks](transboostler.md) | TransBoostler | Thais Luca | How to choose the predicate mapping by meaning? |
| 2024 | [A Utility-Driven Approach to Instance-Based Transfer Learning for Boosted Relational Dependency Networks](util-brdn.md) | UTIL-BRDN | Cainã Figueiredo Pereira | How to reuse the source data instead of the source model? |
| 2026 | [Utility-Driven Multi-Mapping Transfer Learning for Relational Domains](multi-mapping-gfl.md) | | Alexandre Silva | How to use several mappings at once without flooding the target? |
| 2026 | [Similarity-based Source Selection for Transfer Learning in Symbolic and Neural Relational Representations](smart-tl.md) | SMART-TL | Thais Luca | Which source domain should we transfer from? |

## How they connect

Each work is cited by author and year, with its method's name when it has one.

- **Santos et al. (2020), TreeBoostler,** sets the frame the others reuse: legal vocabulary
  mappings between a source and a target domain, and RDN-Boost as the learner.
- **Luca et al. (2021–2024), TransBoostler,** keeps TreeBoostler's map-then-revise pipeline
  and replaces how the mapping is found: by similarity of the predicates' names in
  pre-trained word embeddings.
- **Pereira (2024), UTIL-BRDN,** changes what is transferred: the source instances,
  translated by a legal mapping, weighted by α-fairness utilities, instead of a source model.
- **Silva (2026)** extends UTIL-BRDN from one mapping at a time to several mappings at once,
  with a target-guided selector and the Generalized Focal Loss.
- **Luca (2026), SMART-TL,** works one step earlier: it ranks candidate source domains
  before any transfer, and is evaluated with TreeBoostler and TransBoostler.

All of them use the same family of benchmarks (IMDB, Cora, UW-CSE, Twitter, Yeast, NELL)
and report AUC-PR on the target domain, but not under the same experimental setup.

## Comparing results across works

The model-based works (Santos et al. 2020; Luca et al. 2021–2024) and the instance-based
works (Pereira 2024; Silva 2026) were evaluated under different experimental setups. Their
published AUC-PR values cannot be put side by side.

| | Model-based: Santos et al. 2020, Luca et al. 2021–2024 | Instance-based: Pereira 2024, Silva 2026 |
| --- | --- | --- |
| RDN-Boost settings | 10 trees, at most 8 leaves, 2 literals per node and depth 3; initial score −1.8; 2 negatives per positive in training | The same |
| Target data | Train on one fold, test on the other folds | The same. Silva (2026) also holds out one fold to validate its selector and tests on F−2 folds |
| Test negatives | **All negatives** | **About 2 negatives per positive, sampled** |
| Mappings | One mapping per pair, chosen by the method: a search over legal mappings (TreeBoostler) or word-embedding similarity (TransBoostler) | Five legal mappings per pair, drawn at random by Pereira (2024) and reused by Silva (2026) in the six pairs they share |
| Reported result | TreeBoostler: one result per pair. TransBoostler: lowest and highest over its configurations | Pereira (2024): best and worst of 500 settings per pair. Silva (2026): best and worst over γ |

What this changes:

- **Absolute AUC-PR is not comparable across the two families.** AUC-PR depends on class
  balance, and testing with all negatives makes the positive class much rarer. For
  `nell_finances`, the target-only baseline is 0.083 in Santos et al. (2020) and 0.062 in
  Luca et al. (2024), against 0.632 in Silva (2026).
- **Compare gains over each work's own target-only baseline.** This is what Silva (2026,
  Section 5.8.2) does. It shows in which scenarios each method benefits from transfer, but
  not by how much more, because the gains lie on different scales.
- **Within the instance-based family the setups match.** Pereira (2024) and the Default
  baseline of Silva (2026) follow the same protocol, so their absolute values can be
  compared directly (Silva 2026, Section 5.8.1).
- **Best results are chosen after the fact.** The best settings of Pereira (2024) and Luca
  et al. (2024), and the best γ of Silva (2026), are selected retrospectively, over very
  different numbers of configurations.
- **No work has re-run the others.** Every cross-work comparison in them uses the numbers
  reported in the original papers. The hub runs its reimplementations of the transfer
  methods under one [shared experiment protocol](../protocol.md): see the
  [comparison](../experiments/comparison.md). SMART-TL is not in it: it ranks sources and
  trains no model.

Source: Thais Luca's D.Sc. thesis (Section 6.2), Pereira (2024, Chapter 5) and Silva
(2026, Sections 5.2, 5.3 and 5.8).
