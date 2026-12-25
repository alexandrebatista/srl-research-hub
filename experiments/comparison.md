# Comparison of the methods

Results of the hub's transfer methods under the [shared protocol](../protocol.md): one
setup for all of them, on the 8 transfer pairs, 5 seeds. Run between 2026-12-22 and
2026-12-25. Every run ended without errors.

## In short

- **No transfer method is clearly better than learning from the target alone.** Mean
  AUC-PR over the 8 pairs goes from 0.528 to 0.564, with RDN-B at 0.559 (Friedman p = 0.61).
  With 8 pairs only large and consistent differences can be detected, so this does not
  show that the methods are equal.
- **The planned main test found no gain of GFL (Silva, 2026) over the mean of the single
  mappings:** 2 pairs won, 5 lost, 1 tied, mean difference −0.008 (Wilcoxon p = 0.38).
- **As a safety barrier, GFL worked only in part.** Its mean is above keeping every
  translated example in 5 pairs and below in 2. Against the worst mapping of each run it is
  above in 4 pairs, tied in 2, and below in 2.
- **The result depends on the pair.** GFL's clearest gain is on imdb → cora (+0.175 over the
  mean of the mappings) and its clearest loss on nell_sports → nell_finances (−0.094).

## Data

[`comparison.csv`](comparison.csv) has the metrics of the 1,945 runs, one per line. The
column `run` says where each comes from:

| `run` | Runs | What |
| --- | --: | --- |
| `pilot` | 450 | imdb → uwcse and imdb → cora, from the [seeds pilot](README.md#how-many-seeds), GFL with its weights only; no `confidence`, `empty_trees` or `seconds`, and `commit` only where it was recorded |
| `main` | 1,125 | the rest of the main scenario |
| `recursion` | 330 | the [second scenario](#second-scenario-recursion-on-twitter-and-yeast) |
| `unweighted` | 40 | the [test without GFL's weights](#what-explains-gfls-two-failures) |

For `gfl`, `beta` = 1 with `unweighted` = True is the control without selection. `empty_trees`
counts the trees, out of 10, that have no clause. AUCs are the engine's. Those of the `main`
runs were recomputed from the predictions: 1,117 of the 1,125 AUC-PR agree within 0.005 and
the other 8 differ by up to 0.11, which does not change the means relevantly. The
predictions are not in the repository.

## Main scenario

No recursion, 10 negatives per positive (about 2 on `twitter`). Mean AUC-PR over training
folds and 5 seeds. "Mean" and "Worst" are UTIL-BRDN (Pereira, 2024) on each of the pair's 5
mappings alone, with alphas 1 / 1 / 1: the mean of the five, and the worst of each run.
"Control" pools the 5 mappings and keeps every translated example.

| Pair | Runs | RDN-B | TreeBoostler | TransBoostler | Mean | Worst | GFL | Control |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| imdb → cora | 25 | 0.339 | 0.304 | 0.204 | 0.590 | 0.308 | 0.765 | 0.743 |
| cora → imdb | 25 | 0.991 | 0.958 | 0.961 | 0.877 | 0.877 | 0.750 | 0.489 |
| imdb → uwcse | 25 | 0.646 | 0.658 | 0.689 | 0.658 | 0.566 | 0.659 | 0.571 |
| uwcse → imdb | 25 | 0.991 | 0.964 | 0.974 | 0.993 | 0.973 | 0.990 | 1.000 |
| twitter → yeast | 20 | 0.132 | 0.130 | 0.134 | 0.130 | 0.119 | 0.119 | 0.100 |
| yeast → twitter | 10 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |
| nell_sports → nell_finances | 15 | 0.273 | 0.272 | 0.256 | 0.201 | 0.138 | 0.108 | 0.165 |
| nell_finances → nell_sports | 15 | 0.766 | 0.753 | 0.674 | 0.732 | 0.695 | 0.726 | 0.662 |
| **Mean of the pairs** | | 0.559 | 0.547 | 0.528 | 0.564 | 0.501 | 0.556 | 0.508 |

Mean AUC-ROC, which does not depend on the ratio of negatives:

| Pair | RDN-B | TreeBoostler | TransBoostler | Mean | Worst | GFL | Control |
| --- | --: | --: | --: | --: | --: | --: | --: |
| imdb → cora | 0.716 | 0.647 | 0.628 | 0.870 | 0.716 | 0.971 | 0.971 |
| cora → imdb | 0.999 | 0.998 | 0.997 | 0.988 | 0.988 | 0.940 | 0.797 |
| imdb → uwcse | 0.963 | 0.963 | 0.965 | 0.962 | 0.949 | 0.964 | 0.951 |
| uwcse → imdb | 0.999 | 0.996 | 0.998 | 1.000 | 0.998 | 0.999 | 1.000 |
| twitter → yeast | 0.601 | 0.603 | 0.606 | 0.605 | 0.580 | 0.593 | 0.521 |
| yeast → twitter | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| nell_sports → nell_finances | 0.766 | 0.767 | 0.759 | 0.722 | 0.649 | 0.544 | 0.694 |
| nell_finances → nell_sports | 0.967 | 0.963 | 0.949 | 0.959 | 0.952 | 0.959 | 0.936 |
| **Mean of the pairs** | 0.814 | 0.805 | 0.800 | 0.826 | 0.792 | 0.809 | 0.796 |

### GFL against the mean of the mappings

The [main test](../protocol.md#statistical-comparison), planned before the runs, except that
the results of the first and third pairs were known from the pilot. The interval is 95%,
Student's t over the 5 seeds' means: it covers the seed only.

| Pair | Difference in AUC-PR | Runs above the mean |
| --- | --: | --: |
| imdb → cora | +0.175 ± 0.024 | 20 of 25 |
| cora → imdb | −0.127 ± 0.159 | 3 of 25 |
| imdb → uwcse | +0.002 ± 0.020 | 16 of 25 |
| uwcse → imdb | −0.003 ± 0.022 | 5 of 25 |
| twitter → yeast | −0.011 ± 0.008 | 3 of 20 |
| yeast → twitter | 0 | 0 of 10, all tied |
| nell_sports → nell_finances | −0.094 ± 0.021 | 0 of 15 |
| nell_finances → nell_sports | −0.005 ± 0.020 | 7 of 15 |

Other comparisons over the pairs, all secondary, with the exact Wilcoxon test (ties left
out) and no correction for making several:

| | Won / lost / tied | Mean difference | p |
| --- | --: | --: | --: |
| **GFL − mean of the mappings (main test)** | 2 / 5 / 1 | −0.008 | 0.38 |
| GFL − control | 5 / 2 / 1 | +0.048 | 0.16 |
| GFL − worst mapping | 4 / 2 / 2 | +0.055 | 0.58 |
| GFL − RDN-B | 2 / 5 / 1 | −0.003 | 0.58 |
| Mean of the mappings − RDN-B | 3 / 4 / 1 | +0.005 | 0.69 |

The Friedman test over RDN-B, TreeBoostler, TransBoostler, the mean of the mappings and GFL
gives p = 0.61, so no post-hoc test is needed.

### What limits these results

- **Two pairs say almost nothing.** Without recursion, every method is at chance on `twitter`
  and near it on `yeast` (chance is 0.33 and 0.09). In effect, 6 pairs tell the methods apart.
- **`imdb` as target is close to its ceiling:** RDN-B alone gets 0.991, so transfer can only
  tie or lose there.
- **On cora → imdb the 5 mappings give identical results,** so there is no choice of mapping to
  protect against.
- **NELL folds share their facts,** which leaks information between training and test
  ([protocol](../protocol.md#folds)).
- **One setting per method.** UTIL-BRDN runs with alphas 1 / 1 / 1, not its best values, and
  GFL with β = 0.25 and γ = 0.5.
- **The seed matters.** On cora → imdb GFL's mean goes from 0.486 to 0.951 between seeds.

## Second scenario: recursion on twitter and yeast

Secondary and descriptive:
[added after seeing the main results](../protocol.md#second-scenario-recursion-on-twitter-and-yeast).
The models read the labels of other test examples, so these are not predictions without test
labels. Mean AUC-PR, with the lowest and highest seed:

| Method | twitter → yeast (20 runs) | yeast → twitter (10 runs) |
| --- | --: | --: |
| RDN-B | 0.728 (0.675–0.767) | 0.571 (0.567–0.584) |
| TreeBoostler | 0.760 (0.722–0.794) | 0.557 (0.522–0.582) |
| TransBoostler | 0.779 (0.763–0.806) | 0.563 (0.551–0.576) |
| Mean of the 5 mappings | 0.606 (0.578–0.644) | 0.518 (0.510–0.529) |
| Worst mapping of each run | 0.436 (0.416–0.471) | 0.458 (0.423–0.480) |
| GFL | 0.609 (0.571–0.645) | 0.543 (0.508–0.575) |
| GFL, recursion in the scorer too | 0.586 (0.538–0.706) | 0.433 (0.412–0.452) |
| Control, no selection | 0.351 (0.310–0.382) | 0.396 (0.375–0.418) |

- **GFL is about level with the mean of the mappings** (+0.003 ± 0.051 and +0.025 ± 0.028) and
  below RDN-B (−0.118 ± 0.073 and −0.029 ± 0.033).
- **The selection protects here:** in both pairs GFL is above the control and the worst
  mapping, in the mean of every seed.
- **Recursion in the scorer does not help,** although it raises the scorer's AUC-PR on the
  training fold from 0.29 to 0.89 and from 0.33 to 0.74. On yeast → twitter it lowers the
  result in all 10 runs. A better scorer did not mean a better selection.
- **On twitter → yeast one mapping is much better than the others:** mapping 12 alone gets
  0.794, the other four 0.508 to 0.604. This is known only from the test folds.

## What explains GFL's two failures

GFL is below the worst single mapping on cora → imdb and nell_sports → nell_finances. These 40
runs repeat it there without its weights. They are a diagnosis on pairs chosen for their
bad results, not a reason to change the method's setting. Mean AUC-PR:

| | cora → imdb | nell_sports → nell_finances |
| --- | --: | --: |
| Worst mapping | 0.877 | 0.138 |
| GFL | 0.750 | 0.108 |
| GFL without weights | 0.750 | 0.092 |
| Control: no selection, no weights | 0.489 | 0.165 |

- **The weights do not explain either.** On cora → imdb the AUC-PR is the same in all 25 runs:
  the weights change the predictions (22 runs, by up to 0.045) but hardly their order. On
  nell_sports → nell_finances the weighted version is better in 11 of 15 runs.
- **On nell_sports → nell_finances the selection itself hurts.** GFL without weights differs
  from the control only in keeping 25% of the examples, and it is lower in all 15 runs
  (−0.073). A possible reason, not tested: GFL keeps the examples whose label the scorer
  gets most wrong, and this scorer is weak (AUC-PR 0.30 to 0.37 on its own training fold), so
  it may favour examples that do not fit the target.
- **On cora → imdb many trees are empty.** Of the 10 trees, 6.2 on average have no clause with
  GFL, 8.2 with the control and 4.9 with a single mapping; the other methods have none. GFL's
  AUC-PR falls with them: 1.00 in the runs with up to 3 empty trees (2 runs), 0.85 with 4 to 7
  (17) and 0.39 with 8 or more (6). The likely cause, not tested, is the engine: it draws a
  few random examples to guide the search for each clause, and when the source examples far
  outnumber the target's, few or none of those drawn come from the target.
