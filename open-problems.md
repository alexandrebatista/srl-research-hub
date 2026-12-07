# Open problems

Each entry says where it came from, what is known and a first experiment.

## Multi-source domain transfer

- **From:** M.Sc. dissertation, future work.
- **Idea:** treat each (source domain, mapping) pair as a channel and transfer from
  several source domains at once.
- **First experiment:** imdb + uwcse → cora with the existing channel pipeline.

## Learning the retention budget

- **From:** M.Sc. dissertation, future work.
- **Idea:** learn the retention fraction β and the class budgets from data instead of
  fixing them (currently β = 0.25).
- **First experiment:** select β on the validation fold and compare with the fixed value.

## Selecting GFL parameters without the test folds

- **From:** M.Sc. dissertation, limitations. γ was selected on the test folds.
- **Idea:** select γ (and α when it is not tied to the selector) on validation data,
  with Bayesian optimization or meta-learning.
- **Known:** on non-relational data, meta-features and tree-dispersion descriptors did
  not predict good parameters out of sample (see below).

## GFL outside relational data

- **From:** post-dissertation study (2026-11).
- **Known so far:** validation-selected parameters give +0.4–0.7 AUC-PR points over
  cross-entropy, but focal-only matches it and α alone never helps. At the population
  level GFL ranks like cross-entropy. Strong prior art: Buja et al. (2005) Beta-family
  tailoring, Robust-GBDT (same formula), Bao and Charoenphakdee (2025).
- **Possible novelty left:** a tail-weight (Beta) dictionary, redundancy analysis, a
  principled tailoring rule.

## Measurement issues in the shared benchmarks

- **From:** M.Sc. dissertation review. See [datasets/README.md](datasets/README.md#known-caveats).
- **Idea:** regenerate type-valid negatives and re-run baselines and transfer methods
  under one protocol (same negatives, all published methods re-run).
- **Why it matters:** current cross-work comparisons rely on reported numbers with
  different negative sampling.

## Evaluation protocol alignment

- **From:** M.Sc. dissertation review. The code shares one validation split per
  training fold, while the text describes a redrawn validation fold per run.
- **Idea:** fix one protocol in code and document it here for future work.
