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
Under the [shared protocol](../protocol.md), it is
`experiment("gfl", ..., beta=1, unweighted=True)`.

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

**Ties in the selector's score decide much of the selection.** The boosted trees give few
distinct probabilities, and `select_source`, like the dissertation's code, breaks ties by
the order of the mappings. With the dissertation's settings (training fold 0, five
mappings, one seed), of the examples that `gfl_multi_mapping`'s selector kept:

| Scenario | Distinct scores (positives / negatives) | Kept | Kept by the order, not the score |
| --- | --: | --: | --: |
| IMDB → UW-CSE | 1 / 1 | 1,217 | 100% |
| UW-CSE → IMDB | 1 / 1 | 380 | 100% |
| Cora → IMDB | 1 / 1 | 4,857 | 100% |
| IMDB → Cora | 1 / 2 | 786 | 99% |
| NELL Sports → NELL Finances | 1 / 1 | 4,059 | 100% |
| NELL Finances → NELL Sports | 5 / 6 | 1,914 | 93% |
| Twitter → Yeast | 28 / 27 | 2,158 | 96% |

- **It varies with the training fold:** for Twitter → Yeast on fold 1 it was 45%, not 96%.
- **Why:** the selector's trees test relations together, such as `student(A), professor(B)`
  at the root for UW-CSE. When a translated source satisfies none of the tests, all its
  examples end in the same leaf and get the same score.
- **Consequence:** in the 100% rows the cut keeps the first mappings of the list, not the
  hardest examples.
- **Effect on AUC-PR:** breaking the ties at random instead (three draws, five runs over
  three scenarios) gave higher values in some runs and lower in others, so no tie rule is
  better on this evidence.
- This was measured with this library; the dissertation's own pipeline was not rerun.

**`experiment()` applies the weights by default and draws the ties at random with the
seed** (see [protocol.md](../protocol.md#running-it)); `gfl_multi_mapping` leaves the
weights out and keeps the order, as the original. The two tie rules compared under the
protocol, without the weights, on the same data (all 5 training folds, seeds 1 to 5, 25
runs per pair, mean AUC-PR):

| Pair | By order | At random | RDN-B alone | Random higher / lower | Range of the difference |
| --- | --: | --: | --: | --: | --: |
| IMDB → UW-CSE | 0.645 | 0.625 | 0.646 | 11 / 14 | −0.157 to +0.187 |
| IMDB → Cora | 0.751 | 0.750 | 0.339 | 10 / 15 | −0.047 to +0.062 |

- The means are close, but a single run can change a lot, more on UW-CSE.
- The share of the kept examples that comes from the first mapping falls from 68% to 37%
  on UW-CSE and from almost 100% to 59% on Cora.
- The rule was chosen because the order of the list is arbitrary, not for these results.

### The dissertation's results, repeated

`gfl_multi_mapping` with the dissertation's setup as run (five mappings, weights not applied,
the hub's stored folds and negatives), seeds 1 to 5, mean AUC-PR over the folds. The
dissertation's column is the range of its five-mapping results over γ, one run each:

| Scenario | Hub: mean (lowest–highest seed) | Dissertation |
| --- | --: | --: |
| IMDB → Cora | 0.673 (0.468–0.755) | 0.711–0.713 |
| Cora → IMDB | 0.997 (0.990–1.000) | 0.995–0.997 |
| IMDB → UW-CSE | 0.800 (0.779–0.818) | 0.806–0.811 |
| UW-CSE → IMDB | 1.000 | 1.000 |
| Twitter → Yeast | 0.813 (0.734–0.892) | 0.816–0.863 |
| NELL Sports → NELL Finances | 1.000 | 0.998–1.000 |
| NELL Finances → NELL Sports | 0.978 (0.972–0.987) | 0.960–0.986 |

- **The two agree:** the dissertation's values are within, or next to, the hub's range on every
  scenario.
- **The seed alone changes the result by up to 0.29** (IMDB → Cora) and 0.16 (Twitter → Yeast).
  The dissertation's largest gain over Default is 0.061, with one run per γ, so gains of that
  size need several seeds to be confirmed. One IMDB → Cora seed is near chance on every fold;
  why is not known.
- **NELL Finances is 1.000 because its facts contain the answer**
  ([datasets](../datasets/README.md#known-caveats)); the shared protocol removes them.
- This checks the selection, not the weights, which were not applied.

### Against the single mappings

The method is meant as a safety barrier against a bad choice of mapping, so it is compared
with the mean of the pair's mappings used alone (see
[protocol.md](../protocol.md#statistical-comparison)). Measured under the protocol, with
all 5 training folds and seeds 1 to 5 (25 runs per pair), mean AUC-PR:

| | IMDB → UW-CSE | IMDB → Cora |
| --- | --: | --: |
| **Mean of the five mappings alone** | 0.658 | 0.590 |
| **GFL, weights applied** | 0.659 | 0.765 |
| GFL, weights not applied | 0.625 | 0.750 |
| Worst mapping of each run | 0.566 | 0.308 |
| Best mapping of each run | 0.725 | 0.793 |
| GFL with weights minus the mean (95%, over seeds) | +0.002 ± 0.020 | +0.175 ± 0.024 |
| GFL with weights: runs above the mean / above the worst | 16 / 25 of 25 | 20 / 22 of 25 |

- **On Cora the barrier worked:** two of the five mappings are poor (0.317) and three good
  (0.764 to 0.783). GFL uses all five and stays close to the good ones, with or
  without the weights.
- **On UW-CSE, with the weights, GFL matches the mean;** without them it is below.
- **On Cora's training fold 0** GFL is slightly below the mean: there all five mappings give
  nearly the same result, so there is no bad choice to avoid.
- **On all 8 pairs the gain does not hold in general:** GFL is above the mean of the mappings in
  2 pairs and below in 5 ([comparison](../experiments/comparison.md)).
- **Limits:** two pairs with the same source. The interval covers the seed only. The results
  of every method and run are in [experiments/README.md](../experiments/README.md#how-many-seeds).

More variants, on IMDB → UW-CSE only:

| Model | Mean AUC-PR | Runs above / below the mapping mean | Runs above the worst mapping |
| --- | --: | --: | --: |
| Weights applied, confidence from the training fold | 0.659 | 16 / 9 | 25 of 25 |
| Weights applied, confidence from a validation fold | 0.629 | 13 / 12 | 20 of 25 |
| Weights not applied (as run) | 0.625 | 12 / 13 | 21 of 25 |
| Random 25% of the translated examples | 0.650 | 11 / 14 | 22 of 25 |
| RDN-B alone | 0.646 | 13 / 12 | 20 of 25 |

- **With the weights, the method matches the mean and was never below the worst mapping.**
  Its CLL is slightly worse than the mapping mean (−0.223 against −0.211).
- **The gain of the weights depends on the confidence:** fixed at 0.2, 0.5 and 0.8 it gave
  0.653, 0.652 and 0.624.
- **A random 25% is close,** so part of the protection may come from mixing mappings and
  not from the selector.
- **Limits of these variants:** one pair. The validation fold was also in the test set.
  Using all the mappings without selection, the direct test of the barrier against too many
  examples, was not measured under the protocol.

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
