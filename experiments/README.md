# Experiments

Scripts that measure open questions of the [shared protocol](../protocol.md). Each runs
as one HTCondor job per line of its `.jobs` file (see [cluster/README.md](../cluster/README.md))
and writes its result as a JSON file in the job's directory.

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

**Status.** Not run yet: it waits for the cluster. The tests run it once with 1 tree on
`twitter` to check that it works, not to measure.
