# Open problems

Questions left open by the group's work, grouped by where they came from. Each entry
says what is already known, when there is something, and a possible first step.

## From UTIL-BRDN

Source: Cainã Figueiredo Pereira's M.Sc. dissertation (2024), conclusion and method chapter.

### Instance-based transfer for other SRL models

- **Idea:** adapt the utility-driven, instance-based method to other SRL models, such as
  Markov logic networks.

### Searching for good mappings

- **Idea:** UTIL-BRDN picks a mapping uniformly at random among the legal ones, as a
  baseline. New search algorithms, or heuristics such as TransBoostler's ranked mapping by
  word embeddings, could choose better mappings.
- **Known:** UTIL-BRDN showed some robustness to poor mappings, and some mappings were
  consistently better than others.

### Other instance-weighting strategies

- **Idea:** weight source instances by a measure of their relevance to the target domain,
  or by other schemes that balance groups of instances.
- **Known:** the multi-mapping work weights instances by how strongly a target-trained
  selector disagrees with their labels (see [below](#from-multi-mapping-transfer-with-the-gfl)).

### Utility-based instance selection outside SRL

- **Idea:** bring utility-based optimization into propositional (tabular) transfer
  learning, in particular for instance selection.

## From SMART-TL

Source: Thais Luca's D.Sc. thesis (2026), Section 8.4.

### Deciding whether to transfer at all

- **Idea:** a measure that says whether transfer should be made, starting with a threshold
  on the divergence.

### Representing larger relational datasets

- **Idea:** sample bottom clauses to make propositionalization feasible on larger datasets,
  try other propositionalization methods and feature selection, and sample graphs (graph
  versions of the NELL datasets could not be built).
- **Also:** Hellinger distance or shrinkage to adjust the KL divergence values.

### Sensitivity of TransBoostler to the word embeddings

- **Idea:** vary the pre-trained word embeddings used to map predicates, to see whether
  they help or hurt.

## From Utility-Driven Multi-Mapping Transfer Learning for Relational Domains

Source: Alexandre Silva's M.Sc. dissertation (2026), "Limitations and Future Work".

### Multi-source domain transfer

- **Idea:** treat each (source domain, mapping) pair as a channel and transfer from
  several source domains at once. UTIL-BRDN's conclusion proposes the same extension.
- **First step:** imdb + uwcse → cora with the existing channel pipeline.

### Learning the retention budget

- **Idea:** learn the retention fraction β and the class budgets from data instead of
  fixing them (currently β = 0.25).

### Selecting GFL parameters without the test folds

- **Idea:** select γ (and α when it is not tied to the selector) on validation data, with
  Bayesian optimization or meta-learning.
- **Known:** on non-relational data, meta-features and tree-dispersion descriptors did not
  predict good parameters out of sample (see below).

### GFL outside relational data

- **Known so far** (post-dissertation study, 2026-11): validation-selected parameters give
  +0.4–0.7 AUC-PR points over cross-entropy, but focal-only matches it and α alone never
  helps. At the population level the GFL ranks like cross-entropy. Strong prior art: Buja
  et al. (2005) Beta-family tailoring, Robust-GBDT (same formula), Bao and Charoenphakdee
  (2025).
- **Possible novelty left:** a tail-weight (Beta) dictionary, redundancy analysis, a
  principled tailoring rule.

## Shared benchmarks and protocol

### Measurement issues in the benchmarks

- **Known:** see [datasets/README.md](datasets/README.md#known-caveats): sampled and
  type-invalid negatives, and different negative sampling across works.
- **Idea:** regenerate type-valid negatives and re-run baselines and transfer methods under
  one protocol, so that cross-work comparisons do not rely on reported numbers.

### Evaluation protocol alignment

- **Known:** in the multi-mapping code, one validation split is shared per training fold,
  while the dissertation describes a validation fold redrawn per run.
- **Idea:** fix one protocol in code and document it here.
