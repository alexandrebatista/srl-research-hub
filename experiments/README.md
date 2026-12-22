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

## How many seeds

**Question.** How much does AUC-PR change with the seed alone, compared with the
differences between methods? The answer sets how many seeds the full comparison needs.

**Jobs.** [`seeds_pilot.jobs`](seeds_pilot.jobs) lists 1,000 jobs: the target-only
baseline, TreeBoostler, TransBoostler, UTIL-BRDN with each of the pair's five mappings
alone, and GFL (Silva, 2026) without and with its weights, on imdb → uwcse and
imdb → cora, all 5 training folds, seeds 1 to 10, with the protocol's defaults (10
negatives per positive, no recursion). They are in seed order, so stopping early still
leaves complete seeds. The five mappings alone give the mean that GFL is compared with
(see [protocol.md](../protocol.md#statistical-comparison)). UTIL-BRDN's alphas are
1 / 1 / 1, so the pilot measures its spread, not its best result. The NELL pairs are left
out because their jobs take much longer.

**Status.** Not run yet.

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
- Using the known labels of neighbours is a valid setting if it is stated; it is not
  prediction without test labels.
- Only RDN-B without transfer was measured, with the hub's negatives and one training fold.

The JSON files are not in the repository. Their predictions were written before a fix to
ties (`fix: keep ties between positive and negative test probabilities`): round them to 12
digits before computing a metric from them.
