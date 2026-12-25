# Shared experiment protocol

One protocol under which every transfer method of the hub is run, so that their results
can be compared directly. The published results of the original works were obtained under
different setups (see [Comparing results across works](works/README.md#comparing-results-across-works));
this protocol replaces those setups for new runs, and does not reproduce the published
numbers.

**Status: decided.** Agreed between 2026-12-20 and 2026-12-23; later decisions carry their
date. The library implements the protocol in `experiment()` (see
[Running it](#running-it)). The results are in
[experiments/comparison.md](experiments/comparison.md).

## Transfer pairs

The pairs evaluated by the original transfer works, restricted to the hub's seven
datasets:

| Pair | Santos (2019) / Santos et al. (2020), TreeBoostler | Luca et al. (2021–2024), TransBoostler | Pereira (2024), UTIL-BRDN | Silva (2026) |
| --- | :-: | :-: | :-: | :-: |
| imdb → cora | ✓ | ✓ | ✓ | ✓ |
| cora → imdb | ✓ | ✓ | ✓ | ✓ |
| imdb → uwcse | ✓ | ✓ | ✓ | ✓ |
| uwcse → imdb | | | | ✓ |
| twitter → yeast | ✓ | ✓ | ✓ | ✓ |
| yeast → twitter | ✓ | ✓ | ✓ | |
| nell_sports → nell_finances | ✓ | ✓ | ✓ | ✓ |
| nell_finances → nell_sports | | ✓ | ✓ | ✓ |

Sources: Santos (2019, Chapter 4); Luca et al. (2024, Section 5.2, Tables 3–6); Silva
(2026, Sections 5.2, 5.3 and 5.8); Pereira (2024) as summarized in
[UTIL-BRDN](works/util-brdn.md).

- TransBoostler's code also configures uwcse → imdb, cora ↔ uwcse, cora ↔ yeast and pairs
  with datasets the hub does not have; they are not among the results of Luca et al.
  (2024), so they are left out.
- Luca (2026), SMART-TL, ranks every candidate source for a target, so it is evaluated on
  all ordered pairs of the seven datasets, not on this list.

## Folds

Every method trains on one fold of the target and is tested on the union of the other
n − 1 folds, once per fold, as all the original works do (for example Luca et al., 2024,
Section 5.1: "training is performed on one fold and testing on the remaining n − 1
folds"). This rule holds for every method in the shared comparison. The source side is part of each
method and is not changed: TreeBoostler and TransBoostler learn trees on the source, while
UTIL-BRDN and Silva (2026) translate source examples.

- **Same test set for every method.** All methods are tested on the same folds for a
  given training fold, so their results pair up.
- **Silva (2026) and its validation fold.** The original method draws a validation fold
  from the other folds, only to measure the selector's confidence, and tests on the
  remaining n − 2: it breaks the rule above, and `twitter` (2 folds) cannot be a target.
  **Decided (2026-12-22):** in the shared comparison the confidence is measured on the
  training fold itself, and the test is on the n − 1 other folds. The confidence comes out
  optimistic (on imdb → uwcse, 0.83 and 0.93, against 0.37 to 0.77 on the other folds),
  but it does not change what is kept: an example's weight only falls as the probability
  of its label rises, so the ranking is the same. Measured on all 8 pairs with γ = 0.5,
  the value used here, one or two training folds each and one seed: the examples kept
  were identical with the confidence of the training fold, of every other fold, and fixed
  at 0.5 and 1. The confidence can matter in two other cases: with a larger γ and a
  confidence close to 1, when many weights reach their floor of 0.01 and tie, and when the
  weights are applied, as they are here, since it then sets how much the source weighs. On
  imdb → uwcse, with the weights, the training fold's confidence gave a mean AUC-PR of
  0.659 and a validation fold's 0.629, with a wide spread between seeds
  ([measurement](works/multi-mapping-gfl.md#against-the-single-mappings)); no other pair
  was measured. `gfl_multi_mapping` keeps the validation fold, as the reproduction of the
  original.
- **NELL folds share their facts.** The NELL folds were built by shuffling the examples
  and cutting them in three; every fold received all the facts (see
  [datasets/raw/README.md](datasets/raw/README.md)). Training and test examples of NELL
  therefore share objects and relations, which is the same leakage that rules out a split
  inside a fold. This comes from the original datasets and affects every published NELL
  result. **Decided:** the folds are kept as they are, for now, and every NELL result
  reports this limitation. Rebuilding them so that folds share no objects is left for
  later.

## Negative examples

Negatives are generated for all seven datasets by one rule, under the closed-world
assumption: every combination of constants of the target predicate's argument types that
is not a positive is a negative. The negatives shipped with `imdb`, `cora` and `uwcse`
and the stored `neg.pl` files of the others are not used. The stored ones of
`twitter`, `yeast` and the NELL datasets are mostly type-invalid (2–35% valid), while
those of `imdb`, `cora` and `uwcse` are all type-valid.

For each fold, with a ratio **R** (a parameter; 10 by default) and a seed:

1. **Constants by type.** Every constant of the fold's facts and positives gets the types
   of the arguments it appears in, as declared by the modes. A constant that appears
   under two types counts in both. The modes were written by hand (see
   [datasets/raw/README.md](datasets/raw/README.md)), so the types are those modes.
2. **Candidates.** Every combination of constants of the target's argument types, within
   the fold: constants of different folds are never combined.
3. **Exclusions.**
   - Positives of **every** fold of the dataset, not only of this fold: the NELL folds
     share their facts, so a pair that is negative in one fold can be positive in another.
     The rule is the same for all datasets.
   - Reflexive combinations, with the same constant in two arguments (such as
     `advisedby(x,x)` or `samevenue(x,x)`). In `cora`, `samevenue(x,x)` appears among the
     positives, so the reflexive combinations that are not listed are probably true, not
     negative.
4. **Sampling.** R × (number of positives of the fold) candidates, uniformly without
   replacement, with the seed. When there are fewer candidates, all are taken and the
   actual ratio is recorded: `twitter` has about 2 type-valid negatives per positive.

The same rule applies to the training fold and the test folds, and to the datasets used
as sources. In training, the engine keeps 2 negatives per positive (the RDN-B settings
below), so R matters mainly for the test sets.

Closed-world negatives per positive, all type-valid combinations, counted on the hub's
folds (2026-12-20), excluding each fold's own positives only (before the other exclusions
of step 3):

| Dataset | Positives | Closed-world negatives | Per positive |
| --- | --: | --: | --: |
| imdb | 382 | 14,236 | 37 |
| uwcse | 113 | 16,601 | 147 |
| cora | 2,775 | 39,702 | 14 |
| twitter | 282 | 564 | 2 |
| yeast | 369 | 92,034 | 249 |
| nell_sports | 394 | 87,301 | 222 |
| nell_finances | 774 | 528,864 | 683 |

The generated negatives are produced by a deterministic function of (dataset, R, seed),
`srltransfer.closed_world_folds`, with tests that pin down this rule; generated folds are
an output, not a source. Two details of it:

- Repeated positives are kept once, and R counts the distinct ones: `cora` has 2,775
  distinct positives in 3,017 lines, and the NELL folds repeat a few.
- UTIL-BRDN's source examples follow the same rule, applied to the source relation that
  the mapping turns into the target. In the NELL datasets that relation can be a fact,
  which every fold repeats: its literals count once, in the first fold.

## Data corrections

- **`nell_finances` facts contain the answer:** `economicsectorcompany(sector,company)` is
  the inverse of the target (see [datasets/README.md](datasets/README.md#known-caveats)).
  It is removed from the facts and modes whenever `nell_finances` is used, as target or
  as source: as a source, a model learned from it rests on that predicate, and the
  mapping carries the rule to a target where it does not hold.
- **Recursion.** `twitter`, `yeast` and the NELL datasets use a `recursion_<target>` copy
  of the positives as facts, but the hub's methods differ on which datasets get it
  (TreeBoostler: none; TransBoostler and SMART-TL: `twitter` and `yeast`; UTIL-BRDN and
  Silva (2026): also the NELL datasets). The trees use the copy through a neighbour of the
  scored example, so on a test fold they read the true labels of other test examples.
  Measured on 2026-12-22 with RDN-B (see
  [experiments/README.md](experiments/README.md#recursion-and-test-labels)): on `twitter`,
  `yeast` and `nell_finances` the whole gain of recursion comes from those labels, and
  without them RDN-B is at chance level; on `nell_sports` recursion makes no difference.
  **Decided (2026-12-23):** in the main scenario no method uses recursion, on any dataset.
  So results on these targets are not comparable with the published ones that had it.
  `experiment()` keeps it as an option (`recursion=True`), off by default. A second
  scenario uses it on two datasets ([below](#second-scenario-recursion-on-twitter-and-yeast)).

## Second scenario: recursion on twitter and yeast

**Decided (2026-12-24).** The pairs `twitter` → `yeast` and `yeast` → `twitter` are also run
with recursion, for every method. The rest of the protocol does not change.

- **Why:** without recursion nothing in the facts of these two datasets tells the target's
  classes apart, so these pairs say little about the methods. In the main scenario's runs
  every method is at chance level on `twitter` and near it on `yeast`.
- **When it was added:** after seeing those runs. It is therefore a secondary, descriptive
  result, reported apart. The planned main test stays on the 8 pairs without recursion,
  and two pairs are too few for a test of their own.
- **What it represents:** a setting where the labels of the other test examples are known.
  The results must say so: they are not predictions without test labels.
- **Why these datasets:** they are the ones on which TransBoostler's code allows recursion.
  UTIL-BRDN and Silva (2026) also used it on the NELL datasets, which stay without it here.
  TreeBoostler's code allows it on none, so with recursion TreeBoostler does not follow its
  original setup.
- **GFL runs twice, with and without recursion in its scorer.** In Silva (2026) only the
  final model has recursion, so on these pairs the scorer stays about as weak as in the
  main scenario and has little information to rank the source examples by. The variant
  (`scorer_recursion=True`) gives the scorer the labels of its training fold, and scores
  each source example with the labels of the other source examples. It reads no test label.
  Its confidence, measured on the training fold, reads that fold's labels. It is a change to the
  published method, decided before any run of it, and both results are reported: `gfl` alone
  is always the published form.

The runs are those of `experiments/run.py` with `--recursion`: RDN-B, TreeBoostler,
TransBoostler, UTIL-BRDN on each of the 5 mappings, GFL, GFL with `--scorer-recursion` and
the control without selection, on every training fold and seeds 1 to 5, 330 runs in all.

## Learning settings

RDN-B as in all the original works: 10 trees, at most 8 leaves, 2 literals per node,
depth 3, initial score −1.8, 2 negatives per positive in training. Each method keeps
its own settings otherwise (mappings, revision, selection), as documented on its page.
Every run is seeded, and the engine is deterministic for a given seed.

The target-only baseline is RDN-B trained on the target fold alone, under the same
protocol.

## Metrics

Per test set: AUC-ROC, AUC-PR, CLL, precision, recall and F1. AUC-PR depends on the
proportion of positives, so every result records R and the actual ratio of its test set.
AUC-ROC does not depend on it.

## Seeds

**Decided (2026-12-23):** 5 seeds, 1 to 5, for every method: each training fold is run 5
times. The seed chooses the sampled negatives, the engine's sampling in training, the
source negatives of UTIL-BRDN and Silva (2026) and the random ties of the latter's
selection. A pilot measured the spread of AUC-PR across seeds on two pairs
([results](experiments/README.md#how-many-seeds)): it is small for GFL and most single
mappings, and up to 0.2 on the same training fold for RDN-B, TreeBoostler and TransBoostler.
So differences that involve these three are less precise, and the results must show the
spread. One seed is not enough: in the recursion measurement, AUC-PR on `yeast`
went from 0.775 to 0.949 on the same training fold with only the seed changed.

## Statistical comparison

The unit of comparison is the pair: the mean over folds and seeds of each method on each
pair. Results across folds are not independent (each fold is in the test set of the other
iterations), so no test treats folds as independent samples. Methods are compared over
the pairs with the Friedman test and the Nemenyi post-hoc test, or the Wilcoxon
signed-rank test for two methods (Demšar, 2006). With 8 pairs these tests have little
power, which the results must state: "not significant" does not mean "equal".

**Decided (2026-12-23):** the main test is planned beforehand and is a single one, GFL against
the mean of the single mappings (below), with the Wilcoxon signed-rank test over the pairs.
The difference on each pair is always reported, not only the p-value. The comparison of all
the methods is secondary. The 8 pairs are kept: they serve to compare the methods under one
methodology, not to claim that one is better in general, which would need more pairs.

**Methods with several mappings (decided 2026-12-22).** The purpose of using several
mappings is to be a safety barrier, against a bad choice of mapping and against too many
source examples: nobody knows beforehand which mapping is good. So GFL is compared with
UTIL-BRDN run on each of the pair's mappings alone:

- **Main criterion:** the mean AUC-PR of the single mappings, for the same pair, training
  fold and seed. This is what an arbitrary choice of mapping gives on average.
- **Barrier:** the worst single mapping of each run, also reported.
- The best single mapping is not a criterion, since choosing it needs the test folds. The
  target-only baseline is the reference without transfer.
- **Control without selection (added 2026-12-23):** all the mappings together, every
  translated example kept, unweighted, no selector. It tells whether a gain over the single
  mappings comes from GFL or from only mixing the mappings. It is the dissertation's Default
  baseline.

## Running it

`srltransfer.experiment` runs one method (`rdnb`, the target-only baseline,
`treeboostler`, `transboostler`, `utilbrdn` or `gfl`) on one training fold with one seed:

```python
from srltransfer import experiment

result = experiment("treeboostler", "uwcse", "imdb", train_fold=0, seed=1)
print(result.evaluation.auc_pr, result.before_revision.auc_pr)
```

With the same target, training fold, R and seed, every method gets the same training and
test examples. Each method's own function (`treeboostler`, `util_brdn`, ...) keeps the
setup of the original work instead.

- **Silva (2026)**, `gfl`, uses all the stored mappings of the pair, keeps 25% of the
  translated examples and applies the GFL weights. **Applying the weights is the main
  setting (decided 2026-12-23)** because it is the method that the dissertation describes:
  its runs left them out only because the engine ignored the weights file
  ([details](works/multi-mapping-gfl.md#running-it)). The pilot's results on two pairs,
  where the weights gave a slightly higher mean, were known when this was decided.
  `unweighted=True` leaves them out, as a comparison that shows their effect. The result's
  `selection` says how many examples each mapping kept and how many the tie rule chose
  instead of the score. **Ties are drawn at random with the seed (decided 2026-12-22)**, unlike the
  original, which keeps the first mappings of the list: that order is arbitrary, and ties
  decide much of the selection (see [its page](works/multi-mapping-gfl.md#running-it)).
  When every score ties, the selection is a random 25% sample of the translated examples.
  **γ is fixed at 0.5 (decided 2026-12-23).** The dissertation's results for γ = 0.2, 1 and 5
  cannot guide the choice: the weights were not applied in those runs, so γ had no effect.
- **The control without selection** is `gfl` with `beta=1, unweighted=True`.
- **SMART-TL** chooses a source and trains no model, so it is not in `experiment()`.
- **UTIL-BRDN** needs a mapping and three alphas. The defaults are the pair's first stored
  mapping and 1 / 1 / 1. The comparison runs each stored mapping alone.
  **The alphas stay at 1 / 1 / 1 (decided 2026-12-23)**, so the results are for the default
  setting, not for the method's best. Pereira (2024) reports the best of 500 settings per
  pair by the AUC-PR on the test folds, which no other method here gets, and the best values
  differ between pairs. Choosing each pair's source and target alphas from the pairs with
  another target does not help: read from the bar charts in the notebook of
  [the author's repository](https://github.com/cainafigueiredo/util-brdn) (averages over
  mappings and warm-up settings, 7 pairs), it gives a mean AUC-PR of about 0.80, against
  0.82 for 1 / 1.

Each run is one job: method, pair, training fold and seed.
[`experiments/run.py`](experiments/run.py) runs it and writes everything about it to its
own file, so that a batch can be resumed and run on a cluster (see
[cluster/README.md](cluster/README.md)).
