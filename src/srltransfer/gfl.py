"""Multi-mapping transfer with generalized focal loss (GFL) scores (Silva, 2026).

Several mappings translate the source data to the target vocabulary. For each target
fold:

1. A scorer, RDN-B trained on the fold without facts of the target predicate, is tested
   on a validation fold drawn from the other folds. Its AUC-PR is the confidence of the
   scores and the lambda of the GFL.
2. The scorer predicts every translated source example. An example whose label it gets
   wrong has a low probability ``c`` and a high GFL weight (``gfl_weight``).
3. With more than one mapping, only the top ``beta`` share of the source examples by
   weight is kept, positives and negatives apart, over all mappings at once
   (``select_source``).
4. The final RDN-B learns from the fold plus the kept source examples and is tested on
   the remaining folds.

As run for the dissertation, the engine ignored the weights file (see
``works/multi-mapping-gfl.md``): only the ranking and the top-``beta`` cut changed
training.
That is the default here. ``weighted=True`` also applies the weights, scaled per mapping
and class to a share of the target's size, as each example's weight in the trees'
regression fit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

from srltransfer.data import Fold, _predicate, list_folds, load_fold, merge_folds, with_recursion
from srltransfer.engine import Evaluation, RDNBoost
from srltransfer.mapping import Mapping
from srltransfer.utilbrdn import RECURSIVE

# Engine default initial log-odds, used in Silva (2026).
LOG_PRIOR = -0.69

# Scores are clipped to [EPSILON, 1 - EPSILON] before the GFL.
EPSILON = 1e-6


@dataclass(frozen=True)
class GflFoldResult:
    """The model trained on target fold ``train_fold``.

    ``scorer_auc_pr`` is the scorer's AUC-PR on ``validation_fold`` (``None`` when no
    scorer ran), ``pool_pos`` and ``pool_neg`` count the translated source examples
    scored, ``selected`` how many were kept, and ``evaluation`` is the test on the
    remaining folds.
    """

    train_fold: int
    validation_fold: int
    scorer_auc_pr: float | None
    pool_pos: int
    pool_neg: int
    selected: int
    evaluation: Evaluation


@dataclass(frozen=True)
class Selection:
    """What the selector did on one target fold.

    ``confidence`` is the scorer's AUC-PR (``None`` when no scorer ran), ``pool_pos`` and
    ``pool_neg`` count the translated source examples, and ``kept`` how many were kept of
    each mapping, in the order given. ``kept_by_tie`` counts those that tie in score with
    an example left out: the tie rule chose them, not the scorer.
    """

    confidence: float | None
    pool_pos: int
    pool_neg: int
    kept: list[int]
    kept_by_tie: int


def gfl_weight(c: float, confidence: float, gamma: float) -> float:
    """GFL weight of an example whose label the scorer predicts with probability ``c``.

    ``w = confidence * (1 - c)**gamma * core(c) + (1 - confidence)``, at least 0.01, where
    ``core(c) = (1 - c**lambda) / lambda`` with ``lambda = confidence``, or ``-log c``
    when lambda is below 1e-4.
    """
    c = min(max(c, EPSILON), 1.0 - EPSILON)
    lam = confidence
    core = -math.log(c) if lam < 1e-4 else (1.0 - c**lam) / lam
    return max(confidence * (1.0 - c) ** gamma * core + (1.0 - confidence), 0.01)


def select_source(
    scores: list[dict[str, tuple[bool, float]]],
    *,
    confidence: float,
    gamma: float,
    beta: float,
    target_counts: tuple[int, int],
    tie_seed: int | None = None,
) -> dict[str, tuple[int, float]]:
    """Pick the source examples to transfer and give each its final weight.

    ``scores`` has one entry per mapping, mapping each translated example to (is
    positive, probability the scorer gives its label). With more than one mapping only
    the ``ceil(beta * n)`` heaviest positives and negatives are kept; ties keep the
    order the examples came in, or are drawn at random with ``tie_seed`` if it is given. An example that two mappings produce is counted once,
    with the last mapping's score. Each kept weight is then scaled so that one mapping's
    weights of one class sum to ``(1 - confidence / 2)`` times the target's count of that
    class (``target_counts`` = positives, negatives), with a floor of 0.001.

    Returns example -> (index of its mapping in ``scores``, weight), positives first.
    """
    pools: tuple[dict, dict] = ({}, {})  # negatives, positives: example -> (mapping, w)
    for index, mapping_scores in enumerate(scores):
        for literal, (positive, c) in mapping_scores.items():
            pools[positive][literal] = (index, gfl_weight(c, confidence, gamma))

    kept = []
    rng = random.Random(tie_seed)
    for positive in (True, False):
        pool = pools[positive]
        chosen = list(pool)
        if len(scores) > 1:
            if tie_seed is not None:
                rng.shuffle(chosen)  # the sort below keeps this order among equal weights
            k = math.ceil(len(pool) * beta)
            chosen = sorted(chosen, key=lambda lit: pool[lit][1], reverse=True)[:k]
        kept.append((positive, chosen))

    share = 1.0 - 0.5 * confidence
    out: dict[str, tuple[int, float]] = {}
    for positive, chosen in kept:
        pool = pools[positive]
        totals: dict[int, float] = {}
        for literal in chosen:
            index, w = pool[literal]
            totals[index] = totals.get(index, 0.0) + w
        allowed = share * target_counts[0 if positive else 1]
        for literal in chosen:
            index, w = pool[literal]
            scale = allowed / totals[index] if totals[index] > 0 else 1.0
            out[literal] = (index, max(w * scale, 0.001))
    return out


def gfl_multi_mapping(
    target: str,
    mappings: list[Mapping],
    *,
    beta: float = 0.25,
    gamma: float = 0.5,
    weighted: bool = False,
    n_trees: int = 10,
    log_prior: float = LOG_PRIOR,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[GflFoldResult]:
    """Run GFL multi-mapping transfer on ``target`` with ``mappings``, once per fold.

    Defaults are Silva (2026)'s: ``beta`` 0.25, 10 trees and the engine's log-prior;
    the dissertation's experiments used ``gamma`` 0.2, 1 and 5. ``weighted=False`` is
    what ran (see the module docstring). With ``beta=1`` and ``weighted=False`` every
    translated example is kept unweighted and no scorer runs: the dissertation's Default
    baseline. ``seed`` fixes the validation folds, the source negatives and the engine.
    Each fold's files go to ``work_dir/foldNN`` (temporary directories without it).
    """
    if not mappings:
        raise ValueError("give at least one mapping")
    for mapping in mappings:
        if mapping.target != target:
            raise ValueError(f"mapping {mapping.id} goes to {mapping.target}, not {target}")
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    recursion = target in RECURSIVE
    folds = {i: load_fold(target, i) for i in list_folds(target)}
    if len(folds) < 3:
        raise ValueError(f"{target} needs at least 3 folds (train, validation, test)")
    target_predicate = next(iter(folds.values())).target

    # Translated without recursion: its facts come from the kept positives only. Each
    # mapping prefixes its constants with its id (``0_david``), as Silva (2026) does:
    # shared constants would let one mapping's facts predict another mapping's examples.
    sources = []
    for mapping in mappings:
        whole = merge_folds([load_fold(mapping.source, i) for i in list_folds(mapping.source)])
        sources.append(mapping.translate_fold(
            whole, target_predicate, seed=seed or 0, prefix=f"{mapping.id}_"
        ))

    rng = random.Random(seed)
    results = []
    for i, train in folds.items():
        validation = rng.choice([j for j in folds if j != i])
        model, selection = fit_with_selection(
            train, sources, folds[validation], beta=beta, gamma=gamma, weighted=weighted,
            recursion=recursion, n_trees=n_trees, log_prior=log_prior, seed=seed,
            work_dir=Path(work_dir) / f"fold{i:02d}" if work_dir else None,
        )
        test = merge_folds([f for j, f in folds.items() if j not in (i, validation)])
        if recursion:
            test = with_recursion(test)
        results.append(GflFoldResult(
            train_fold=i,
            validation_fold=validation,
            scorer_auc_pr=selection.confidence,
            pool_pos=selection.pool_pos,
            pool_neg=selection.pool_neg,
            selected=sum(selection.kept),
            evaluation=model.evaluate(test),
        ))
    return results


def fit_with_selection(
    train: Fold,
    sources: list[Fold],
    confidence_fold: Fold,
    *,
    beta: float,
    gamma: float,
    weighted: bool,
    recursion: bool,
    n_trees: int,
    log_prior: float,
    seed: int | None,
    work_dir: Path | None,
    tie_seed: int | None = None,
    scorer_recursion: bool = False,
) -> tuple[RDNBoost, Selection]:
    """Steps 1 to 4 of the method (see the module docstring) on one target fold.

    ``sources`` has one translated source fold per mapping, without recursion, and the
    scorer's confidence is its AUC-PR on ``confidence_fold``. ``tie_seed`` is
    ``select_source``'s. With ``scorer_recursion`` the scorer also has recursion, unlike in
    Silva (2026): it learns from ``train``'s labels and scores each source example with the
    labels of its mapping's other source examples as facts.
    """
    scored = [k for k, s in enumerate(sources) if s.pos and s.neg]
    folds = [sources[k] for k in scored]
    confidence = None
    if weighted or (beta < 1 and len(sources) > 1):
        scorer = RDNBoost(
            n_trees=n_trees, log_prior=log_prior, seed=seed,
            work_dir=work_dir / "scorer" if work_dir else None,
        )
        extend = with_recursion if scorer_recursion else (lambda fold: fold)
        scorer.fit(extend(_without_target_facts(train)))
        confidence = min(max(scorer.evaluate(extend(confidence_fold)).auc_pr, 0.0), 1.0)
        scores = [_label_probabilities(s, scorer.evaluate(extend(s)).probabilities) for s in folds]
    else:
        scores = [{lit: (True, 0.5) for lit in s.pos} | {lit: (False, 0.5) for lit in s.neg}
                  for s in folds]
    chosen = select_source(
        scores,
        confidence=confidence if confidence is not None else 0.0,
        gamma=gamma,
        beta=beta,
        target_counts=(len(train.pos), len(train.neg)),
        tie_seed=tie_seed,
    )
    model = RDNBoost(
        n_trees=n_trees, log_prior=log_prior, seed=seed,
        work_dir=work_dir / "model" if work_dir else None,
    )
    model.fit(
        with_recursion(train) if recursion else train,
        _transfer_fold(folds, chosen, recursion) if chosen else None,
        example_weights={lit: w for lit, (_, w) in chosen.items()} if weighted else None,
    )
    kept = [0] * len(sources)
    for index, _ in chosen.values():
        kept[scored[index]] += 1
    return model, Selection(
        confidence=confidence,
        pool_pos=len({lit for s in folds for lit in s.pos}),
        pool_neg=len({lit for s in folds for lit in s.neg}),
        kept=kept,
        kept_by_tie=_kept_by_tie(scores, chosen),
    )


def _kept_by_tie(scores: list[dict[str, tuple[bool, float]]], chosen: dict) -> int:
    """How many of the ``chosen`` have the same class and score as an example left out."""
    pool = {lit: score for mapping_scores in scores for lit, score in mapping_scores.items()}
    left_out = {score for lit, score in pool.items() if lit not in chosen}
    return sum(pool[lit] in left_out for lit in chosen)


def _without_target_facts(fold: Fold) -> Fold:
    """``fold`` without facts of its target predicate or its recursion copy."""
    drop = {fold.target, f"recursion_{fold.target}"}
    return Fold(
        fold.dataset, fold.target, fold.pos, fold.neg,
        [f for f in fold.facts if _predicate(f) not in drop],
        [m for m in fold.modes if _predicate(m) != f"recursion_{fold.target}"],
    )


def _label_probabilities(fold: Fold, p_true: dict[str, float]) -> dict[str, tuple[bool, float]]:
    """Each example of ``fold`` -> (is positive, probability of its own label)."""
    out = {lit: (True, p_true[lit]) for lit in fold.pos}
    out.update({lit: (False, 1.0 - p_true[lit]) for lit in fold.neg})
    return out


def _transfer_fold(sources: list[Fold], chosen: dict[str, tuple[int, float]], recursion: bool) -> Fold:
    """The kept examples, with the facts of every mapping that kept at least one."""
    used = sorted({index for index, _ in chosen.values()})
    pos = [lit for s in sources for lit in s.pos if lit in chosen]
    neg = [lit for s in sources for lit in s.neg if lit in chosen]
    facts = merge_folds([sources[i] for i in used]).facts if used else []
    pos, neg = list(dict.fromkeys(pos)), list(dict.fromkeys(neg))
    if recursion:
        facts = facts + [f"recursion_{p}" for p in pos]
    first = sources[0]
    return Fold(first.dataset, first.target, pos, neg, facts, first.modes)
