"""UTIL-BRDN (Pereira, 2024): instance-based transfer with alpha-fairness utilities.

The whole source dataset is translated to the target vocabulary by one mapping and
learned together with the target data, each source and target example's gradient scaled
by the utility of its domain (see ``RDNBoost``). Following the "cross-validation for
transfer learning" of Pereira (2024), the model trains on one target fold and is tested
on all the other folds, once per fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from srltransfer.data import Fold, list_folds, load_fold, with_recursion
from srltransfer.engine import Evaluation, RDNBoost
from srltransfer.mapping import Mapping

# Datasets learned with recursion on the target, as in Pereira (2024), Table 5.1.
RECURSIVE = frozenset({"twitter", "yeast", "nell_finances", "nell_sports"})

# Initial log-odds of Pereira (2024).
LOG_PRIOR = -1.8


@dataclass(frozen=True)
class FoldResult:
    """The model trained on target fold ``train_fold``, tested on the other folds."""

    train_fold: int
    evaluation: Evaluation


def util_brdn(
    target: str,
    mapping: Mapping | None,
    *,
    source_alpha: float = 1.0,
    target_alpha: float = 1.0,
    alpha_from_tree: int = 1,
    n_trees: int = 10,
    log_prior: float = LOG_PRIOR,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[FoldResult]:
    """Run UTIL-BRDN on ``target`` with the source data of ``mapping``, once per fold.

    Without a mapping it is the RDN-B baseline of Pereira (2024) under the same
    protocol. The other parameters are the paper's: alphas ``source_alpha`` and
    ``target_alpha`` from tree ``alpha_from_tree`` on (K_w), 10 trees and an initial
    log-prior of -1.8; every source example weighs 1. ``seed`` fixes both the engine and
    the sampling of source negatives. Each fold's files go to ``work_dir/foldNN``
    (a temporary directory per fold when ``work_dir`` is not given).
    """
    if mapping is not None and mapping.target != target:
        raise ValueError(f"mapping {mapping.id} goes to {mapping.target}, not {target}")
    recursion = target in RECURSIVE
    folds = {i: load_fold(target, i) for i in list_folds(target)}
    if recursion:
        folds = {i: with_recursion(f) for i, f in folds.items()}
    target_predicate = next(iter(folds.values())).target

    source = None
    if mapping is not None:
        whole = _merge([load_fold(mapping.source, i) for i in list_folds(mapping.source)])
        source = mapping.translate_fold(
            whole, target_predicate, recursion=recursion, seed=seed or 0
        )

    results = []
    for i, train in folds.items():
        model = RDNBoost(
            n_trees=n_trees,
            source_alpha=source_alpha,
            target_alpha=target_alpha,
            alpha_from_tree=alpha_from_tree,
            log_prior=log_prior,
            seed=seed,
            work_dir=Path(work_dir) / f"fold{i:02d}" if work_dir else None,
        )
        model.fit(train, source)
        test = _merge([f for j, f in folds.items() if j != i])
        results.append(FoldResult(i, model.evaluate(test)))
    return results


def _merge(folds: list[Fold]) -> Fold:
    """One fold with the examples and facts of ``folds``; repeated lines are kept once."""
    def union(lists):
        return list(dict.fromkeys(x for xs in lists for x in xs))

    first = folds[0]
    return Fold(
        dataset=first.dataset,
        target=first.target,
        pos=union(f.pos for f in folds),
        neg=union(f.neg for f in folds),
        facts=union(f.facts for f in folds),
        modes=first.modes,
    )
