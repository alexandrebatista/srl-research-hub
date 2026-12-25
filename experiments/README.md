# Experiments

Scripts that measure open questions of the [shared protocol](../protocol.md). Each runs
as one HTCondor job per line of its `.jobs` file (see [cluster/README.md](../cluster/README.md))
and writes its result as a JSON file in the job's directory.

## One experiment of the protocol

[`run.py`](run.py) runs one method on one pair, training fold and seed under the shared
protocol, and is what every comparison job runs:

```bash
python experiments/run.py treeboostler uwcse imdb 0 1   # method, target, source, fold, seed
```

The JSON file has the settings, the metrics (`null` for one that the engine could not
compute), the score of every test example, the trees, the actual ratio of negatives,
time, memory and the code's commit. If the job fails, it has the error and the end of the
engine's log instead.

## Comparison of the methods

The results of the full comparison, 8 pairs and every method, are in
[comparison.md](comparison.md).

## How many seeds

**Question.** How much does AUC-PR change with the seed alone, compared with the
differences between methods? The answer sets how many seeds the full comparison needs.

**Jobs.** [`seeds_pilot.jobs`](seeds_pilot.jobs) lists 1,000 jobs: the target-only
baseline, TreeBoostler, TransBoostler, UTIL-BRDN with each of the pair's five mappings
alone, and GFL (Silva, 2026) with and without its weights, on imdb → uwcse and
imdb → cora, all 5 training folds, seeds 1 to 10, with the protocol's defaults (10
negatives per positive, no recursion). They are in seed order, so stopping early still
leaves complete seeds. The five mappings alone give the mean that GFL is compared with
(see [protocol.md](../protocol.md#statistical-comparison)). UTIL-BRDN's alphas are
1 / 1 / 1, so the pilot measures its spread, not its best result. The NELL pairs are left
out because their jobs take much longer.

**Results.** Run on 2026-12-22 with seeds 1 to 5, half of the list: enough for these
questions, and seeds 6 to 10 can be added later. The jobs ended without errors.
[`seeds_pilot.csv`](seeds_pilot.csv) has the metrics of the 500 runs. Of these, 250 come
from the pilot's jobs (commit `2bec130`, `run` = `pilot`) and 250 from measurements made
earlier the same day with the same protocol and seeds (`earlier`). Nine of the earlier runs
were repeated with the merged experiment code, and their AUC-PR, AUC-ROC, CLL and trees were
identical. In the CSV, `gfl` is GFL without the weights and `gfl_weighted` with them: when
the pilot ran, `gfl` did not apply them by default. Now it does, and `--unweighted` leaves
them out. The JSON files, with every prediction, are not in the repository.

Mean over the 5 training folds and 5 seeds (25 runs per cell). "Spread" is the standard
deviation between seeds on the same training fold:

| Method | imdb → uwcse: AUC-PR | Spread | AUC-ROC | imdb → cora: AUC-PR | Spread | AUC-ROC |
| --- | --: | --: | --: | --: | --: | --: |
| RDN-B, target only | 0.646 | 0.084 | 0.963 | 0.339 | 0.160 | 0.716 |
| TreeBoostler | 0.658 | 0.100 | 0.963 | 0.304 | 0.097 | 0.647 |
| TransBoostler | 0.689 | 0.106 | 0.965 | 0.204 | 0.205 | 0.628 |
| UTIL-BRDN, mapping 20 / 0 | 0.628 | 0.060 | 0.958 | 0.764 | 0.014 | 0.967 |
| UTIL-BRDN, mapping 21 / 1 | 0.698 | 0.056 | 0.967 | 0.317 | 0.104 | 0.716 |
| UTIL-BRDN, mapping 22 / 2 | 0.690 | 0.050 | 0.966 | 0.783 | 0.025 | 0.976 |
| UTIL-BRDN, mapping 23 / 3 | 0.692 | 0.058 | 0.966 | 0.770 | 0.014 | 0.974 |
| UTIL-BRDN, mapping 24 / 4 | 0.580 | 0.050 | 0.951 | 0.317 | 0.104 | 0.716 |
| *Mean of the five mappings* | 0.658 | | 0.962 | 0.590 | | 0.870 |
| GFL, weights not applied | 0.625 | 0.068 | 0.958 | 0.750 | 0.014 | 0.971 |
| GFL, weights applied | 0.659 | 0.047 | 0.964 | 0.765 | 0.027 | 0.971 |

- **The spread depends on the method.** GFL and most single mappings vary little. RDN-B,
  TreeBoostler and TransBoostler vary up to 0.2 on the same training fold.
- **On cora the results of those three fall in two groups:** every run is either below 0.45
  or above 0.7, so their means describe no typical run.
- **Precision by number of seeds.** 95% half-width of the difference between GFL with the
  weights and each method (Student's t over the seeds' means; the values for 10 seeds
  assume the same standard deviation):

  | Compared with | uwcse, 5 seeds | uwcse, 10 seeds | cora, 5 seeds | cora, 10 seeds |
  | --- | --: | --: | --: | --: |
  | Mean of the mappings | 0.020 | 0.012 | 0.024 | 0.014 |
  | RDN-B | 0.056 | 0.032 | 0.081 | 0.047 |
  | TreeBoostler | 0.086 | 0.050 | 0.056 | 0.032 |
  | TransBoostler | 0.093 | 0.054 | 0.097 | 0.056 |

  These intervals cover the seed only, not the choice of pair or of folds.
- **On cora, TreeBoostler and TransBoostler are below the target-only baseline.** This is not
  an error in the hub's code, which repeats the published results on the published data
  (see [Transfer to cora](#transfer-to-cora)).
- **Limits:** two pairs with the same source, one setting of each method.

## Transfer to cora

**Question.** In the pilot, TreeBoostler and TransBoostler are below RDN-B on imdb → cora. Is
that the methods, or an error in the hub's reimplementation?

**Results.** Run on 2026-12-23 at commit `a2bdbba`, 5 seeds, all 5 training folds. AUC-ROC,
which does not depend on the ratio of negatives, next to Luca (2021), Table 4.4 (Euclidean
distance). "Stored" are the hub's folds as they are; "original" have fold 2's negatives as in
TransBoostler's repository:

| Model | Luca (2021) | Hub, stored negatives | Hub, original negatives |
| --- | --: | --: | --: |
| RDN-B | 0.558 | 0.556 | |
| TreeBoostler, before revision | 0.574 | 0.569 | |
| TreeBoostler | 0.606 | 0.600 | |
| TransBoostler, before revision | 0.500 | 0.500 | 0.500 |
| TransBoostler | 0.589 | 0.553 | 0.587 |

- **The code agrees; the data did not.** The gap in TransBoostler is all in training fold 2,
  where the hub stores 1,162 negatives and the original has 2,222
  ([datasets](../datasets/README.md#known-caveats)). The original results, published in the
  repository with their logs, are near 0.85 on that fold in 30 of 37 runs and 0.55 in the
  others. Crossing code and data on it, 5 runs each:

  | AUC-ROC on fold 2 | Hub's negatives | Original negatives |
  | --- | --: | --: |
  | Original code | 0.55 in 5 of 5 | 0.84 to 0.86 in 4, 0.55 in 1 |
  | Hub's code | 0.55 in 5 of 5 | 0.84 in 3, 0.55 in 2 |

- **What is transferred says little about cora.** `movie(C, A), movie(C, B)` becomes
  `venue(C, A), venue(C, B)` in TreeBoostler (4 of 5 stored folds; in the other the engine
  chose a test on `haswordvenue`). It is true only when both venues are the same constant: it
  covers the 495 positives of the form `samevenue(x, x)` and no other example. In
  TransBoostler it becomes `author(C, A), author(C, B)`, which no pair of venues satisfies, so
  the model before revision gives every example the same score.
- **The order of the methods depends on the negatives.** TreeBoostler is above RDN-B with the
  stored negatives (0.600 and 0.556) and below it with the protocol's 10 per positive (0.647
  and 0.716). Why the protocol's negatives favour RDN-B was not tested.
- **AUC-PR is not directly comparable** with the original's even on the same data: its test
  sets keep repeated examples, and the hub's count each once. On cora this lowers the share of
  positives from 0.379 to 0.359 in the first fold.

The protocol draws its own negatives, so the cut in fold 2 does not affect its results.

## Recursion and test labels

**Question.** With recursion, a fold gets a `recursion_<target>` copy of its positives as
facts, and the copy is also made on the test folds, as in the original works. The trees
use it through a neighbour of the scored example: on `twitter`, for example,
`follows(U, A), recursion_accounttype(U, B)` reads the type of an account that follows
`A`. The mode marks that argument with `` ` ``, so the literal takes a new variable and
the scored example does not read its own label. But on a test fold, the neighbours'
labels are the true test labels, which are not known when predicting. How much does
this raise the results?

**Script.** [`recursion_leak.py`](recursion_leak.py) trains RDN-B (10 trees, initial
score −1.8) on one fold and tests it on the union of the other folds, three ways:

| Variant | Model | Test folds |
| --- | --- | --- |
| `test_labels` | with recursion | with the `recursion_` facts of their positives (current practice) |
| `no_test_labels` | the same model | the `recursion_` modes, none of those facts |
| `no_recursion` | without recursion | without recursion |

It also counts the model's `recursion_<target>` literals, and those on exactly the head's
arguments (which would read the scored example's own label). `nell_finances` loses
`economicsectorcompany`, the inverse of its target, as the protocol says. The negatives
are those of the hub's folds (about 2 per positive): the protocol's generated negatives
are not implemented yet.

**Jobs.** [`recursion_leak.jobs`](recursion_leak.jobs): `twitter`, `yeast`, `nell_sports`
and `nell_finances`, every training fold, seeds 1 to 3 (36 jobs). On the submit machine,
after `cluster/setup_env.sh`:

```bash
cp experiments/recursion_leak.jobs ~/srltransfer-cluster/jobs.txt
```

```bash
cd ~/srltransfer-cluster && condor_submit job.sub
```

Each job writes `recursion-leak-<dataset>-fold<NN>-seed<S>.json`, updated after each
model and each variant:

| Field | Content |
| --- | --- |
| `status`, `error`, `engine_log_tail` | `running`, `done` or `failed`; if it failed, why |
| `variants.<name>.metrics` | AUC-PR, AUC-ROC, CLL, precision, recall, F1 and its threshold |
| `variants.<name>.predictions` | `[example, label, P(true)]` for every test example, so other metrics can be computed later |
| `models.<name>` | the trees, the learner's settings, and the `recursion_<target>` literal counts |
| `fit_seconds`, `evaluate_seconds`, `engine_peak_mb` | time per step, and the largest engine process's memory |
| `train_size`, `test_size` | positives, negatives and facts |
| `commit`, `host`, `python`, `memory_limit_mb`, `started`, `updated` | where, when and with which code it ran |

A job that fails, or reaches its time limit (`--max-hours`, 12 by default), keeps what it
measured before, with `status` `failed`. A job removed with `condor_rm` sends nothing
back.

**Reading the results.** If `test_labels` is clearly above `no_test_labels`, the test
labels are being read, and recursion on the test folds must change in the protocol. The
gap between `no_test_labels` and `no_recursion` shows whether a model that learned with
recursion loses when those facts are missing.

**Results.** Run on 2026-12-22 with the code of commit `e435eed`; the 36 jobs ended without
errors. Mean AUC-PR over training folds and seeds, with the lowest and highest run:

| Dataset | Runs | `test_labels` | `no_test_labels` | `no_recursion` |
| --- | --: | --- | --- | --- |
| `twitter` | 6 | 0.981 (0.971–0.992) | 0.338 (0.317–0.364) | 0.322 (0.313–0.327) |
| `yeast` | 12 | 0.865 (0.680–0.949) | 0.336 (0.327–0.346) | 0.340 (0.331–0.351) |
| `nell_finances` | 9 | 0.598 (0.474–0.676) | 0.318 (0.310–0.327) | 0.302 (0.291–0.311) |
| `nell_sports` | 9 | 0.967 (0.938–0.994) | 0.953 (0.913–0.988) | 0.966 (0.937–0.992) |

With about 2 negatives per positive, a model that guesses gets about 0.33.

- On `twitter`, `yeast` and `nell_finances`, in every fold and seed, the gain of recursion
  disappears without the test labels, and RDN-B is at chance level with or without
  recursion. On `nell_sports` recursion makes no difference.
- Almost every `recursion_` literal has the form `recursion_<target>(new variable, B)`,
  with `B` the head's second argument: the label of another example. None is on exactly
  the head's arguments. Facts that relate an object to itself, through which an example
  could read its own label, do not explain the gain: leaving those examples out changes
  the AUC-ROC from 0.907 to 0.894 on `yeast` and from 0.697 to 0.695 on `nell_finances`.
- **Part of the gain with test labels probably comes from the type-invalid negatives.** Of the
  hub's stored negatives, 98% on `twitter`, 65% on `yeast`, 97% on `nell_sports` and 88% on
  `nell_finances` have in the second argument a constant of another type, such as an account
  where the type of account goes. A rule that asks whether that constant is the label of some
  neighbour rejects them at once. With the protocol's type-valid negatives, RDN-B with
  recursion gets 0.571 on `twitter`, not 0.981, with about the same ratio of negatives
  ([comparison](comparison.md#second-scenario-recursion-on-twitter-and-yeast)). Published
  results with recursion on such negatives may be raised by the same effect.
- Using the known labels of neighbours is a valid setting if it is stated; it is not
  prediction without test labels.
- Only RDN-B without transfer was measured, with the hub's negatives and one training fold.

The JSON files are not in the repository. Their predictions were written before a fix to
ties (`fix: keep ties between positive and negative test probabilities`): round them to 12
digits before computing a metric from them.
