# Open problems

Questions left open by the group's work, grouped by where they came from. Each entry
says what is already known, when there is something, and a possible first step.

## From Santos (2019), TreeBoostler

Source: Rodrigo Azevedo Santos's M.Sc. dissertation (2019), Section 5.1.

### Stochastic search in revision

- **Idea:** let the pruning operator generate different prunings at random and expand nodes
  from these candidates, and allow several possible expansions of a path instead of only
  the best split. This may help revision escape local optima, since pruning now follows a
  deterministic criterion.

### Transfer with constants and numeric values

- **Idea:** transfer regression trees whose clauses contain constants or numeric values.
  Constants from different domains may be related (a movie genre and a field of study),
  and so may numeric measures.
- **Known:** neither TreeBoostler nor the related work it compares with allows transfer
  when clauses contain constants or numeric values.

### New revision operators for boosted trees

- **Idea:** design new operators to revise boosted relational regression trees. Unlike
  revising independent clauses, paths in a tree share inner nodes, and each tree depends on
  the ones before it.

### Measuring domain similarity before transferring

- **Idea:** compute how similar two domains are before transferring, to avoid negative
  transfer.
- **Known:** taken up by Luca (2026), SMART-TL, which ranks candidate source domains by KL
  divergence (see [below](#from-luca-2026-smart-tl)).

## From Luca (2021), TransBoostler

Source: Thais Luca's M.Sc. dissertation (2021), Section 5.1.

### Choosing among the top-N most similar predicates

- **Idea:** instead of taking the most similar target predicate, keep the top-N most
  similar ones and pick the one whose node gives the best split (weighted variance), as
  TreeBoostler does.

### Optimal predicate matching

- **Idea:** find the mapping with the Hungarian algorithm, which solves maximum-weight
  bipartite matching exactly, instead of the greedy approach that only approximates it.

### Richer information for mapping

- **Idea:** combine the argument types with the predicate names, or use more information
  such as the height of a predicate in the tree, to find better mappings. A simpler step is
  to test other similarity metrics.
- **Known:** Luca et al. (ILP 2022) combine several word-embedding similarity measures.

### Word embedding methods and contexts

- **Idea:** explore other word embedding methods and the data they were trained on, since
  results depend on the embedding method used.
- **Known:** still open in Luca (2026); see
  [Sensitivity of TransBoostler to the word embeddings](#sensitivity-of-transboostler-to-the-word-embeddings).

### Whether to transfer at all

- **Idea:** understand whether to transfer from one domain to another.
- **Known:** Luca (2026), SMART-TL, ranks source domains before transfer and proposes a
  divergence threshold as a next step (see [below](#deciding-whether-to-transfer-at-all)).

### The mapping component in other SRL models

- **Idea:** apply the word-embedding mapping component to other, more general relational
  models.

## From Pereira (2024), UTIL-BRDN

Source: Cainã Figueiredo Pereira's M.Sc. dissertation (2024), Chapter 6 and Sections 4.3 and 4.5.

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
- **Known:** Silva (2026) weights instances by how strongly a target-trained
  selector disagrees with their labels (see [below](#from-silva-2026)).

### Multiple source domains

- **Idea:** extend the utility-driven approach to transfer from several source domains at
  once.
- **Known:** Silva (2026) pools several mappings of a single source domain; none of the works
  in this hub transfers from several source domains. Silva (2026) proposes the same extension
  (see [Multi-source domain transfer](#multi-source-domain-transfer)).

### Utility-based instance selection outside SRL

- **Idea:** bring utility-based optimization into propositional (tabular) transfer
  learning, in particular for instance selection.

## From Luca (2026), SMART-TL

Source: Thais Luca's D.Sc. thesis (2026), Chapter 8: Section 8.4 (future work) and the
limitations discussed in Sections 8.2 and 8.3.

### Deciding whether to transfer at all

- **Idea:** a measure that says whether transfer should be made, starting with a threshold
  on the divergence.

### Better divergence estimates

- **Idea:** use the Hellinger distance or shrinkage techniques to adjust the KL divergence
  values, and a more robust method to learn the domains' underlying probabilities.

### Representing larger relational datasets

- **Idea:** sample bottom clauses so that propositionalization stays feasible on larger
  datasets, try other propositionalization methods, and apply feature selection, since
  propositionalization may introduce redundant features.
- **Known:** with semi-propositionalization of bottom clauses, SMART-TL was ineffective on
  the NELL datasets, possibly because the smaller bottom clauses carry less information.

### Logic data as graphs

- **Idea:** try other ways of turning logic-based data into heterogeneous graphs, sample
  graphs (graph versions of the NELL datasets could not be built with the available
  resources), and evaluate on more datasets.
- **Known:** on SRL datasets converted to graphs, transfer with GraphBridge underperformed
  learning from scratch, possibly because the conversion loses semantic information. For
  GNNs, SMART-TL took longer than testing every source–target pair.

### Sensitivity of TransBoostler to the word embeddings

- **Idea:** vary the pre-trained word embeddings used to map predicates, to see whether
  they help or hurt.

## From Silva (2026)

Source: Alexandre Luis Batista da Silva's M.Sc. dissertation (2026), Sections 6.3 (future work)
and 5.9 (limitations). "GFL outside relational data" comes from a later study, not from the
dissertation.

### Multi-source domain transfer

- **Idea:** treat each (source domain, mapping) pair as a channel and transfer from
  several source domains at once. UTIL-BRDN's conclusion proposes the same extension.
- **First step:** imdb + uwcse → cora with the existing channel pipeline.

### Learning the retention budget

- **Idea:** learn the retention fraction β and the class budgets from data instead of
  fixing them (currently β = 0.25).

### Selecting GFL parameters without the test folds

- **Idea:** select γ (and α when it is not tied to the selector) on validation data, with
  Bayesian optimization or meta-learning, so that reported gains do not depend on choices
  made on the test folds. In the dissertation γ was chosen on the test folds, so the best
  results are optimistic, and tuning γ adds to the already high cost of training RDN-Boost.
- **Known:** on non-relational data, meta-features and tree-dispersion descriptors did not
  predict good parameters out of sample (see below).
- **Known:** in the dissertation's runs the weights were not applied, so γ changed
  nothing; the differences between γ columns are run-to-run variation (see
  [Running it](works/multi-mapping-gfl.md#running-it)).

### Working without a target validation fold

- **Idea:** evaluate the selector without holding out a target fold.
- **Known:** the method needs one target fold for validation, so it tests on F−2 folds
  instead of F−1 and needs targets with at least three folds. This excluded yeast → twitter,
  since twitter has two folds. Without the weights the validation is not needed: with
  γ = 0.5 the confidence did not change which examples were kept (see
  [protocol.md](protocol.md#folds)). With the weights applied, measuring the confidence on
  the training fold did not hurt on imdb → uwcse, the only pair measured
  ([table](works/multi-mapping-gfl.md#against-the-single-mappings)); the other pairs stay open.

### A selector that tells the translated examples apart

- **Known:** the selector often gives the same score to most translated examples, since
  its trees test relations that the translated source does not satisfy, so the tie rule
  makes much of the selection ([measurement](works/multi-mapping-gfl.md#running-it)).
- **Open:** a score that separates the examples, for example one learned from relations
  that the mapping does translate.

### When the selection hurts

- **Known:** on nell_sports → nell_finances, keeping the top 25% gave a lower AUC-PR than
  keeping everything in all 15 runs, and a scorer with a higher AUC-PR did not select better
  on twitter and yeast ([results](experiments/comparison.md)).
- **Open:** why, and how to tell beforehand.

### When the baseline is already strong

- **Known:** when the Default baseline is already strong, as in imdb → cora and
  cora → imdb, the pipeline brings no gain. A way to tell in advance when transfer will not
  help is open; see also [Deciding whether to transfer at all](#deciding-whether-to-transfer-at-all).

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
  one protocol, so that cross-work comparisons do not rely on reported numbers. Done for the
  8 pairs: [comparison of the methods](experiments/comparison.md).
- **Open:** more pairs. With 8, of which 2 are at or near chance without recursion, only large
  and consistent differences can be detected.

### Empty trees when the source outnumbers the target

- **Known:** on cora → imdb about half or more of the trees learned with translated examples
  have no clause, and AUC-PR falls with them
  ([measurement](experiments/comparison.md#what-explains-gfls-two-failures)).
- **First step:** test the suspected cause, the few random examples that the engine draws to
  guide each search, by drawing them from the target or drawing more.

### Evaluation protocol alignment

- **Known:** in the multi-mapping code, one validation split is shared per training fold,
  while the dissertation describes a validation fold redrawn per run.
- **Idea:** fix one protocol in code. Done: [protocol.md](protocol.md) and `experiment()`, with
  the [comparison of the methods](experiments/comparison.md) under it.
