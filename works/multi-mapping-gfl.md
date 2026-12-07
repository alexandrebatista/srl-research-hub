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

## Limitations and open questions

The method needs a target validation fold, and its focusing parameter was selected on the
test folds. See [open problems](../open-problems.md).
