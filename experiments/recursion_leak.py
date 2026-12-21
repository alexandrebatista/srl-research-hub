"""Measure whether the recursion facts of the test folds let RDN-B read test labels.

With recursion, a fold gets a ``recursion_<target>`` copy of its positives as facts, and
the hub applies it to the test folds too (as the original works do). A tree can then use
the true label of another test example, a neighbour of the one it scores, which is not
known at prediction time. This job trains RDN-B on one fold of a recursive dataset and
tests it on the union of the other folds (the shared protocol, protocol.md) in three ways:

- ``test_labels``: model with recursion, test folds with the recursion facts of their
  positives (the current practice).
- ``no_test_labels``: the same model, test folds with the recursion modes but none of
  those facts, so test labels cannot be read.
- ``no_recursion``: model trained and tested without recursion.

It also counts the model's ``recursion_<target>`` literals, and those whose arguments are
exactly the head's, which would read the scored example's own label.

``nell_finances`` loses ``economicsectorcompany``, the inverse of its target, as the
protocol says. Negatives are those of the hub's folds (about 2 per positive), since the
protocol's generated negatives are not implemented yet.

Usage: python experiments/recursion_leak.py DATASET TRAIN_FOLD SEED [--trees N]
Writes recursion-leak-<dataset>-fold<NN>-seed<S>.json in the current directory. Meant to
run as an HTCondor job (cluster/README.md; the job list is recursion_leak.jobs).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import tempfile
from pathlib import Path

from srltransfer import RDNBoost, list_folds, load_fold, with_recursion
from srltransfer.data import Fold, _predicate, merge_folds

# The initial score of the shared protocol (and of the original works).
LOG_PRIOR = -1.8
# Relations that repeat or invert a dataset's target, removed as the protocol says.
INVERSES = {"nell_finances": "economicsectorcompany"}


def prepare(dataset: str, fold: int) -> Fold:
    """A fold of ``dataset`` without the relation that inverts its target, if any."""
    loaded = load_fold(dataset, fold)
    inverse = INVERSES.get(dataset)
    if inverse is None:
        return loaded
    return dataclasses.replace(
        loaded,
        facts=[f for f in loaded.facts if _predicate(f) != inverse],
        modes=[m for m in loaded.modes if _predicate(m) != inverse],
    )


def without_recursion_facts(fold: Fold) -> Fold:
    """``fold`` with its recursion modes but none of its ``recursion_`` facts."""
    return dataclasses.replace(fold, facts=[f for f in fold.facts if not f.startswith("recursion_")])


def recursion_literals(trees: list[str], target: str) -> dict[str, int]:
    """How many ``recursion_<target>`` literals the trees use, and how many on the head's
    arguments (A, B, ... in the order of the head), which read the example's own label."""
    literal = re.compile(rf"recursion_{re.escape(target)}\(([^)]*)\)")
    counts = {"literals": 0, "on_head": 0}
    for tree in trees:
        for line in tree.splitlines():
            head = re.match(rf"\(?{re.escape(target)}\(([^)]*)\)", line.strip())
            if head is None:
                continue
            head_args = [a.strip() for a in head.group(1).split(",")][:-1]  # drop the weight
            for match in literal.finditer(line):
                counts["literals"] += 1
                if [a.strip() for a in match.group(1).split(",")] == head_args:
                    counts["on_head"] += 1
    return counts


def variants(train: Fold, test: Fold) -> dict[str, tuple[Fold, Fold]]:
    """The (training fold, test fold) of each variant, as the module's docstring says."""
    test_with = with_recursion(test)
    return {
        "test_labels": (with_recursion(train), test_with),
        "no_test_labels": (with_recursion(train), without_recursion_facts(test_with)),
        "no_recursion": (train, test),
    }


def measure(dataset: str, train_fold: int, seed: int, n_trees: int, work_dir: Path) -> dict:
    folds = list_folds(dataset)
    if train_fold not in folds:
        raise ValueError(f"{dataset} has no fold {train_fold}; available: {folds}")
    test_folds = [f for f in folds if f != train_fold]
    train = prepare(dataset, train_fold)
    test = merge_folds([prepare(dataset, f) for f in test_folds])

    def metrics(evaluation) -> dict:
        return {k: getattr(evaluation, k) for k in ("auc_pr", "auc_roc", "cll", "precision", "recall", "f1")}

    results, models = {}, {}
    for name, (train_set, test_set) in variants(train, test).items():
        key = "recursion" if train_set is not train else "plain"
        if key not in models:  # test_labels and no_test_labels share one model
            models[key] = RDNBoost(n_trees=n_trees, log_prior=LOG_PRIOR, seed=seed, work_dir=work_dir / key)
            models[key].fit(train_set)
        results[name] = metrics(models[key].evaluate(test_set))
    return {
        "dataset": dataset,
        "train_fold": train_fold,
        "test_folds": test_folds,
        "seed": seed,
        "n_trees": n_trees,
        "test_positives": len(test.pos),
        "test_negatives": len(test.neg),
        **results,
        "recursion_literals": recursion_literals(models["recursion"].trees, train.target),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("train_fold", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--trees", type=int, default=10)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="recursion-leak-") as work_dir:
        result = measure(args.dataset, args.train_fold, args.seed, args.trees, Path(work_dir))
    out = Path(f"recursion-leak-{args.dataset}-fold{args.train_fold:02d}-seed{args.seed}.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("test_labels", "no_test_labels", "no_recursion")}))


if __name__ == "__main__":
    main()
