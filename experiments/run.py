"""Run one experiment of the shared protocol (protocol.md) and record everything about it.

Usage: python experiments/run.py METHOD TARGET SOURCE TRAIN_FOLD SEED
           [--ratio R] [--recursion] [--scorer-recursion] [--trees N] [--mapping ID]
           [--source-alpha A] [--target-alpha A] [--alpha-from-tree K] [--beta B]
           [--unweighted] [--max-hours H]

SOURCE is ``-`` for ``rdnb``, the target-only baseline. Writes, in the current directory,
run-<method>-<source>-<target>-fold<NN>-seed<S>.json: metrics, every test example's score,
trees, times, memory, settings and code commit. The options that differ from their
defaults go in the file name too, so runs with other settings never share a file. If the
job fails or reaches its time limit, the file has the error and the end of the engine's
log. Meant to run as an HTCondor job (cluster/README.md).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import tempfile
import time
from pathlib import Path

from records import engine_peak_mb, environment, failure, save, size, time_limit
from srltransfer import Evaluation, experiment, load_mappings

# Command-line options that change the experiment -> experiment()'s parameters.
SETTINGS = {
    "ratio": "ratio", "recursion": "recursion", "scorer_recursion": "scorer_recursion",
    "trees": "n_trees", "mapping": "mapping",
    "source_alpha": "source_alpha", "target_alpha": "target_alpha", "alpha_from_tree": "alpha_from_tree",
    "beta": "beta", "unweighted": "unweighted",
}


def metrics(evaluation: Evaluation) -> dict:
    """The metrics without the scores; ``None`` for one the engine could not compute."""
    values = dataclasses.asdict(evaluation)
    del values["probabilities"]
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in values.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("method")
    parser.add_argument("target")
    parser.add_argument("source", type=lambda s: None if s == "-" else s, help="- for rdnb")
    parser.add_argument("train_fold", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--ratio", type=float, default=10.0, help="negatives per positive (default: 10)")
    parser.add_argument("--recursion", action="store_true")
    parser.add_argument("--scorer-recursion", action="store_true", help="recursion in gfl's scorer too")
    parser.add_argument("--trees", type=int, default=10)
    parser.add_argument("--mapping", type=int, help="mapping id, for utilbrdn (default: the pair's first)")
    parser.add_argument("--source-alpha", type=float, default=1.0)
    parser.add_argument("--target-alpha", type=float, default=1.0)
    parser.add_argument("--alpha-from-tree", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.25,
                        help="share of the source examples gfl keeps (default: 0.25)")
    parser.add_argument("--unweighted", action="store_true", help="gfl without its weights")
    parser.add_argument("--max-hours", type=float, default=12, help="stop after this long (default: 12)")
    args = parser.parse_args(argv)

    settings = {option: getattr(args, option) for option in SETTINGS}
    changed = "".join(
        f"-{option.replace('_', '')}{'' if value is True else value}"
        for option, value in settings.items() if value != parser.get_default(option)
    )
    path = Path(
        f"run-{args.method}-{args.source or 'none'}-{args.target}"
        f"-fold{args.train_fold:02d}-seed{args.seed}{changed}.json"
    )
    result = {
        "status": "running", "method": args.method, "target": args.target, "source": args.source,
        "train_fold": args.train_fold, "seed": args.seed, "settings": settings, **environment(),
    }
    save(result, path)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="run-") as work_dir:
        try:
            with time_limit(args.max_hours):
                parameters = {SETTINGS[option]: value for option, value in settings.items()}
                if args.mapping is not None:
                    parameters["mapping"] = _mapping(args.source, args.target, args.mapping)
                run = experiment(
                    args.method, args.target, args.source, train_fold=args.train_fold,
                    seed=args.seed, work_dir=work_dir, **parameters,
                )
        except Exception as error:
            result |= failure(error, Path(work_dir))
            raise
        else:
            scores = run.evaluation.probabilities
            result |= {
                "status": "done",
                "train_size": size(run.train),
                "test_size": size(run.test),
                "test_ratio": len(run.test.neg) / len(run.test.pos),
                "metrics": metrics(run.evaluation),
                "before_revision": metrics(run.before_revision) if run.before_revision else None,
                "selection": dataclasses.asdict(run.selection) if run.selection else None,
                "trees": run.trees,
                "predictions": [[e, 1, scores[e]] for e in run.test.pos]
                + [[e, 0, scores[e]] for e in run.test.neg],
            }
        finally:
            result["seconds"] = round(time.monotonic() - start, 1)
            result["engine_peak_mb"] = engine_peak_mb()
            save(result, path)
    print(path, result["metrics"])


def _mapping(source: str | None, target: str, mapping_id: int):
    found = [m for m in load_mappings(source, target) if m.id == mapping_id]
    if not found:
        raise ValueError(f"no mapping {mapping_id} from {source} to {target}")
    return found[0]


if __name__ == "__main__":
    main()
