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
