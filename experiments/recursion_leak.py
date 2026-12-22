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

Usage: python experiments/recursion_leak.py DATASET TRAIN_FOLD SEED [--trees N] [--max-hours H]
Writes recursion-leak-<dataset>-fold<NN>-seed<S>.json in the current directory, updated
after each model and each variant: metrics, every test example's score, trees, times,
memory, settings and code commit. If the job fails or reaches its time limit, the file
keeps what was measured, with the error. Meant to run as an HTCondor job
(cluster/README.md; the job list is recursion_leak.jobs).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import re
import resource
import signal
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from srltransfer import RDNBoost, list_folds, load_fold, with_recursion
from srltransfer.data import Fold, _predicate, merge_folds

# The initial score of the shared protocol (and of the original works).
LOG_PRIOR = -1.8
# The learner's settings to record with each model.
PARAMETERS = (
    "n_trees", "node_size", "max_tree_depth", "neg_pos_ratio", "n_clauses", "n_cycles",
    "source_alpha", "target_alpha", "alpha_from_tree", "log_prior", "seed",
)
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


def save(result: dict, path: Path) -> None:
    """Write ``result`` to ``path`` in one step, so the file is never half written."""
    result["updated"] = _now()
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(partial, path)


def measure(dataset: str, train_fold: int, seed: int, n_trees: int, work_dir: Path, path: Path) -> dict:
    """Run the job, writing to ``path`` after each model and each variant."""
    folds = list_folds(dataset)
    if train_fold not in folds:
        raise ValueError(f"{dataset} has no fold {train_fold}; available: {folds}")
    test_folds = [f for f in folds if f != train_fold]
    train = prepare(dataset, train_fold)
    test = merge_folds([prepare(dataset, f) for f in test_folds])
    result = {
        "status": "running",
        "dataset": dataset,
        "train_fold": train_fold,
        "test_folds": test_folds,
        "seed": seed,
        "train_size": _size(train),
        "test_size": _size(test),
        "commit": os.environ.get("SRLTRANSFER_COMMIT"),  # set by cluster/run_job.sh
        "host": platform.node(),
        "python": platform.python_version(),
        "memory_limit_mb": os.environ.get("SRLTRANSFER_MEMORY_MB"),
        "started": _now(),
        "models": {},
        "variants": {},
    }
    save(result, path)
    models = {}
    try:
        for name, (train_set, test_set) in variants(train, test).items():
            key = "recursion" if train_set is not train else "plain"
            if key not in models:  # test_labels and no_test_labels share one model
                model = RDNBoost(n_trees=n_trees, log_prior=LOG_PRIOR, seed=seed, work_dir=work_dir / key)
                parameters = {k: v for k, v in vars(model).items() if k in PARAMETERS}
                start = time.monotonic()
                model.fit(train_set)
                result["models"][key] = {
                    "parameters": parameters,
                    "fit_seconds": round(time.monotonic() - start, 2),
                    "recursion_literals": recursion_literals(model.trees, train.target),
                    "trees": model.trees,
                }
                models[key] = model
                result["engine_peak_mb"] = _engine_peak_mb()
                save(result, path)
            start = time.monotonic()
            evaluation = models[key].evaluate(test_set)
            metrics = dataclasses.asdict(evaluation)
            scores = metrics.pop("probabilities")
            result["variants"][name] = {
                "metrics": metrics,
                "evaluate_seconds": round(time.monotonic() - start, 2),
                "predictions": [[e, 1, scores[e]] for e in test_set.pos]
                + [[e, 0, scores[e]] for e in test_set.neg],
            }
            result["engine_peak_mb"] = _engine_peak_mb()
            save(result, path)
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        logs = sorted(work_dir.glob("*/*.log"), key=lambda log: log.stat().st_mtime)
        result["engine_log_tail"] = logs[-1].read_text()[-4000:] if logs else ""
        save(result, path)
        raise
    result["status"] = "done"
    save(result, path)
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _size(fold: Fold) -> dict[str, int]:
    return {"pos": len(fold.pos), "neg": len(fold.neg), "facts": len(fold.facts)}


def _engine_peak_mb() -> float:
    """Peak resident memory of the largest engine process so far."""
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)  # bytes on macOS, else KB


def _time_is_up(signum, frame):
    raise TimeoutError("the job reached its time limit (--max-hours)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("train_fold", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--trees", type=int, default=10)
    parser.add_argument("--max-hours", type=float, default=12, help="stop, keeping what was measured (default: 12)")
    args = parser.parse_args(argv)
    path = Path(f"recursion-leak-{args.dataset}-fold{args.train_fold:02d}-seed{args.seed}.json")
    signal.signal(signal.SIGALRM, _time_is_up)
    signal.setitimer(signal.ITIMER_REAL, args.max_hours * 3600)
    try:
        with tempfile.TemporaryDirectory(prefix="recursion-leak-") as work_dir:
            result = measure(args.dataset, args.train_fold, args.seed, args.trees, Path(work_dir), path)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({name: record["metrics"] for name, record in result["variants"].items()}))


if __name__ == "__main__":
    main()
