# Utility-Driven Multi-Mapping Transfer Learning for Relational Domains (2026)

**Alexandre Luis Batista da Silva**, M.Sc. dissertation, COPPE/UFRJ, December 2026.
Advisors: Gerson Zaverucha and Daniel Sadoc Menasché.

- Dissertation: "Utility-Driven Multi-Mapping Transfer Learning for Relational Domains".
- Code: https://github.com/alexandrebatista/mestrado
- Data used: the [datasets](../datasets/README.md) and [mappings](../mappings/README.md) in
  this hub.

## The problem

Instance-based transfer (UTIL-BRDN) uses one vocabulary mapping at a time, while a pair of
domains admits several legal mappings. Concatenating the data from several mappings can
cause negative transfer and *source-data flooding*, where noisy mapped evidence dominates
the target learner.

## The idea

Treat each mapping as an independent *transfer channel*, and let the target domain decide
which mapped instances are worth keeping and how much each one should count.

## How it works

1. Generate the legal mappings for a source–target pair and translate the source data with
   each of them (one channel per mapping).
2. Train an RDN-Boost *selector* on the target domain and score how strongly it disagrees
   with the label of each mapped source instance.
3. Keep the top-β instances across all channels, normalize volume per channel and per
   class, and weight each instance with the **Generalized Focal Loss**, which adds focal
   modulation to UTIL-BRDN's α-fairness utility (it recovers that utility when the focal
   parameter is zero).
4. Train the final RDN-Boost model on the target data plus the weighted source instances.

## What it showed

From the dissertation: over seven relational transfer scenarios, the method can exploit
several mappings while retaining only a fraction of the mapped source data, improving
robustness to negative transfer and reducing source-data flooding.

## Running it

`srltransfer.gfl_multi_mapping` runs the method under the dissertation's protocol. For
each target fold, the selector is trained on that fold and validated on another fold
drawn at random; the final model trains on the fold plus the kept source examples and is
tested on the remaining folds. Each mapping prefixes its constants with its id
(`0_david`), so mappings share no constants. With `beta=1` and `weighted=False` every
translated example is kept unweighted and no selector runs: the Default baseline.

```python
from srltransfer import gfl_multi_mapping, load_mappings

mappings = load_mappings("twitter", "yeast")          # mappings 10-14
gfl = gfl_multi_mapping("yeast", mappings, gamma=0.2, seed=1)
default = gfl_multi_mapping("yeast", mappings, beta=1.0, seed=1)
```

**The weights were not applied in the dissertation's runs.** The engine it pins
(`133c42c`) read the weights file but matched none of its lines to a training example
(fixed in `af9378f`, see the [engine notes](https://github.com/alexandrebatista/srl-research-hub/blob/main/src/srltransfer/jars/README.md)),
so every example weighed 1. What changed training was the selector's ranking and the
top-β cut. `gfl_multi_mapping` does the same by default; `weighted=True` also applies the
weights, as the dissertation describes them.

Effect of the weights, measured on the dissertation's own pipeline with the engine as run
and with the fix, seeded so that both see the same folds and data (3 seeds, 1 round each,
mean AUC-PR over the folds):

| Scenario | Mappings | Default | Weights not applied (as run) | Weights applied |
| --- | --- | --- | --- | --- |
| Twitter → Yeast | 10–14 | 0.719 | 0.876 | 0.865 |
| IMDB → UW-CSE | 20–24 | 0.766 | 0.814 | 0.800 |
| Twitter → Yeast | 10 | — | 0.734 | 0.782–0.797 |
| IMDB → UW-CSE | 20 | — | 0.823 | 0.792–0.793 |

- **With five mappings, the gain over Default comes from the selection.** Applying the
  weights changed AUC-PR by about −0.01.
- **With one mapping** nothing is cut, so the method as run is unweighted transfer of all
  the data. Applying the weights gained 0.05–0.06 on one pair and lost 0.03 on the other.
- **γ had no effect as run:** with five mappings the results were identical for γ = 0.2,
  1 and 5, and with the weights applied γ barely mattered. Without fixed seeds, two runs of
  the same configuration differed by up to 0.11 AUC-PR.

The same check with `gfl_multi_mapping` (Twitter → Yeast, mappings 10–14, seeds 1 and 2,
4 folds): Default 0.677 / 0.576, GFL with γ = 0.2 0.841 / 0.892, with the weights applied
0.801 / 0.873. Runs with the same seed repeat exactly; to compare methods, run several
seeds and pair the results by seed.

## Future work

From Sections 6.3 (future work) and 5.9 (limitations) of the dissertation. Each item is also
listed, with what is known since, in [open problems](../open-problems.md#from-silva-2026).

- **Multi-source domain transfer:** treat each source–mapping pair as a channel and
  transfer from several source domains at once ([entry](../open-problems.md#multi-source-domain-transfer)).
- **Learning the retention budget:** learn the retention fraction and the class budgets
  from data ([entry](../open-problems.md#learning-the-retention-budget)).
- **Selecting GFL parameters without the test folds:** γ was chosen on the test folds, so
  the best results are optimistic ([entry](../open-problems.md#selecting-gfl-parameters-without-the-test-folds)).
- **Working without a target validation fold:** the method needs targets with at least
  three folds ([entry](../open-problems.md#working-without-a-target-validation-fold)).
- **When the baseline is already strong:** the pipeline brings no gain there
  ([entry](../open-problems.md#when-the-baseline-is-already-strong)).
