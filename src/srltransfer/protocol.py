"""The shared experiment protocol (``protocol.md``): one setup to compare every method.

``closed_world_folds`` gives a dataset's folds as the protocol defines them: negatives
generated under the closed-world assumption and the data corrections applied.
``experiment`` runs one method on those folds: it trains on one target fold and is tested
on the union of the others. For the same target, training fold, ratio and seed, every
method gets the same training and test examples.

The functions of each method (``treeboostler``, ``util_brdn``, ...) keep the setup of the
original works instead, to compare with the published results.
"""

from __future__ import annotations

import dataclasses
import itertools
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

from srltransfer.data import Fold, _predicate, list_folds, load_fold, merge_folds, with_recursion
from srltransfer.engine import Evaluation, RDNBoost
from srltransfer.gfl import Selection, fit_with_selection
from srltransfer.mapping import Mapping, _schema, _split, load_mappings
from srltransfer.transboostler import TRANSBOOSTLER_JAR, embedding_transfer_file
from srltransfer.treeboostler import TRANSFER_JAR, map_and_revise, search_transfer_file
from srltransfer.utilbrdn import RECURSIVE

METHODS = ("rdnb", "treeboostler", "transboostler", "utilbrdn", "gfl")

# Relations that invert a dataset's target, and so contain the answer.
INVERSES = {"nell_finances": "economicsectorcompany"}

# Initial log-odds of every method.
LOG_PRIOR = -1.8

# Silva (2026)'s share of source examples kept, and its gamma, which changes the weights
# but not which examples are kept.
GFL_BETA, GFL_GAMMA = 0.25, 0.5


@dataclass(frozen=True)
class ExperimentResult:
    """One run: the data it used, the final model's trees and its results on ``test``.

    ``before_revision`` is the mapped model's evaluation (TreeBoostler* and
    TransBoostler* in the papers) and ``selection`` what GFL's selector kept; each is
    ``None`` for the other methods.
    """

    train: Fold
    test: Fold
    evaluation: Evaluation
    trees: list[str]
    before_revision: Evaluation | None = None
    selection: Selection | None = None


def experiment(
    method: str,
    target: str,
    source: str | None = None,
    *,
    train_fold: int,
    seed: int,
    ratio: float = 10,
    recursion: bool = False,
    scorer_recursion: bool = False,
    n_trees: int = 10,
    mapping: Mapping | None = None,
    source_alpha: float = 1.0,
    target_alpha: float = 1.0,
    alpha_from_tree: int = 1,
    beta: float = GFL_BETA,
    unweighted: bool = False,
    work_dir: Path | str | None = None,
) -> ExperimentResult:
    """Run ``method`` (one of ``METHODS``) from ``source`` to ``target`` under the protocol.

    ``rdnb`` is the target-only baseline and takes no source. ``ratio`` is the number of
    negatives per positive, in the source too. With ``recursion``, twitter, yeast and the
    NELL datasets get their ``recursion_<target>`` facts, on the test folds too: the
    neighbours' test labels are then known to the model. ``scorer_recursion`` gives those
    facts to ``gfl``'s scorer too, which Silva (2026) leaves without them; it reads only
    training and source labels. ``mapping`` (by default the
    first stored one for the pair) and the alphas belong to ``utilbrdn``. ``gfl`` uses all
    the stored mappings of the pair and applies the weights that Silva (2026) describes;
    ``unweighted`` leaves them out, as in that work's runs. ``beta`` is the share of the
    translated examples it keeps; ``beta=1`` with ``unweighted`` keeps them all as they are
    and runs no selector, the control without selection. Two more differences from those
    runs (``protocol.md``): the selector's confidence is measured on the training fold, and
    ties in its score are drawn at random. ``seed`` fixes the negatives, those ties and the
    engine. Files go to ``work_dir``, a temporary directory by default.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; known: {', '.join(METHODS)}")
    if method == "rdnb" and source is not None:
        raise ValueError("rdnb takes no source")
    if method != "rdnb" and source is None:
        raise ValueError(f"{method} needs a source dataset")
    if source == target:
        raise ValueError("source and target datasets must differ")
    if method != "utilbrdn" and (mapping, source_alpha, target_alpha, alpha_from_tree) != (None, 1.0, 1.0, 1):
        raise ValueError("mapping and the alphas are only for utilbrdn")
    if method != "gfl" and unweighted:
        raise ValueError("unweighted is only for gfl")
    if scorer_recursion and not (method == "gfl" and recursion):
        raise ValueError("scorer_recursion is only for gfl with recursion")
    if method != "gfl" and beta != GFL_BETA:
        raise ValueError("beta is only for gfl")
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    if train_fold not in list_folds(target):
        raise ValueError(f"{target} has no fold {train_fold}; available: {list_folds(target)}")
    work_dir = Path(work_dir).resolve() if work_dir else Path(tempfile.mkdtemp(prefix="srltransfer-"))

    def folds_of(dataset: str) -> dict[int, Fold]:
        folds = closed_world_folds(dataset, ratio=ratio, seed=seed)
        if recursion and dataset in RECURSIVE:
            folds = {i: with_recursion(f) for i, f in folds.items()}
        return folds

    folds = folds_of(target)
    train = folds[train_fold]
    test = merge_folds([f for i, f in folds.items() if i != train_fold])

    if method in ("treeboostler", "transboostler"):
        jar, transfer_file = {
            "treeboostler": (TRANSFER_JAR, search_transfer_file),
            "transboostler": (TRANSBOOSTLER_JAR, embedding_transfer_file),
        }[method]
        [result] = map_and_revise(
            merge_folds(list(folds_of(source).values())), folds, transfer_file,
            jar=jar, n_trees=n_trees, seed=seed, work_dir=work_dir, train_folds=[train_fold],
        )
        return ExperimentResult(train, test, result.evaluation, result.trees, result.parameter_learning)

    if method == "gfl":
        # Each mapping has its own constants, as in ``gfl_multi_mapping``.
        sources = [
            _translate(m, train.target, ratio, seed, False, prefix=f"{m.id}_")
            for m in load_mappings(source, target)
        ]
        model, selection = fit_with_selection(
            train, sources, train, beta=beta, gamma=GFL_GAMMA, weighted=not unweighted,
            recursion=recursion and target in RECURSIVE, n_trees=n_trees, log_prior=LOG_PRIOR,
            seed=seed, work_dir=work_dir, tie_seed=seed,
            scorer_recursion=scorer_recursion and target in RECURSIVE,
        )
        return ExperimentResult(train, test, model.evaluate(test), model.trees, selection=selection)

    translated = None
    if method == "utilbrdn":
        mapping = mapping or load_mappings(source, target)[0]
        if (mapping.source, mapping.target) != (source, target):
            raise ValueError(f"mapping {mapping.id} goes from {mapping.source} to {mapping.target}, "
                             f"not from {source} to {target}")
        translated = _translate(mapping, train.target, ratio, seed, recursion and target in RECURSIVE)
    model = RDNBoost(
        n_trees=n_trees, log_prior=LOG_PRIOR, seed=seed, work_dir=work_dir,
        source_alpha=source_alpha, target_alpha=target_alpha, alpha_from_tree=alpha_from_tree,
    ).fit(train, translated)
    return ExperimentResult(train, test, model.evaluate(test), model.trees)


def closed_world_folds(dataset: str, *, ratio: float = 10, seed: int = 0) -> dict[int, Fold]:
    """The folds of ``dataset`` under the protocol, by fold number.

    Each fold's negatives are ``ratio`` per distinct positive, drawn with ``seed`` from
    every combination of the fold's constants of the target's argument types, except the
    positives of any fold and combinations that repeat a constant; all of them if there
    are fewer. Repeated positives are kept once, and the relation that inverts the target
    (``INVERSES``) is removed.
    """
    if not ratio > 0:
        raise ValueError("ratio must be positive")
    folds = _corrected_folds(dataset)
    positives = {_constants(p) for f in folds.values() for p in f.pos}
    out = {}
    for i, fold in folds.items():
        pos = list(dict.fromkeys(fold.pos))
        neg = _closed_world_negatives(
            fold.target, _schema(fold.modes), pos, fold.facts,
            count=round(ratio * len(pos)), exclude=positives, seed=f"{dataset}-{i}-{seed}",
        )
        out[i] = dataclasses.replace(fold, pos=pos, neg=neg)
    return out


def _translate(
    mapping: Mapping, target_predicate: str, ratio: float, seed: int, recursion: bool, prefix: str = "source"
) -> Fold:
    """The source folds in the target's vocabulary, with the protocol's negatives.

    The mapping may turn another relation of the source into the examples. When that
    relation is a fact shared by several folds (NELL), its literals count in the first.
    """
    relation = mapping.source_relation_for(target_predicate)
    folds = _corrected_folds(mapping.source)
    exclude = {
        _constants(x) for f in folds.values() for x in f.facts + f.pos if _predicate(x) == relation
    }
    seen: set[str] = set()
    translated = []
    for i, fold in folds.items():
        def negatives(relation, schema, pos, facts):
            new = [p for p in dict.fromkeys(pos) if p not in seen]
            seen.update(new)
            drawn = _closed_world_negatives(
                relation, schema, pos, facts, count=round(ratio * len(new)), exclude=exclude,
                seed=f"{mapping.source}-{i}-{seed}",
            )
            exclude.update(map(_constants, drawn))
            return drawn

        translated.append(mapping.translate_fold(
            fold, target_predicate, recursion=recursion, sample_negatives=negatives, prefix=prefix,
        ))
    return merge_folds(translated)


def _constants(literal: str) -> tuple[str, ...]:
    return tuple(_split(literal)[1])


def _corrected_folds(dataset: str) -> dict[int, Fold]:
    folds = {i: load_fold(dataset, i) for i in list_folds(dataset)}
    inverse = INVERSES.get(dataset)
    if inverse is None:
        return folds
    return {
        i: dataclasses.replace(
            f,
            facts=[x for x in f.facts if _predicate(x) != inverse],
            modes=[m for m in f.modes if _predicate(m) != inverse],
        )
        for i, f in folds.items()
    }


def _closed_world_negatives(
    relation: str,
    schema: dict[str, list[str]],
    pos: list[str],
    facts: list[str],
    *,
    count: int,
    exclude: set[tuple[str, ...]],
    seed: str,
) -> list[str]:
    """``count`` type-valid combinations for ``relation``, without repeating a constant."""
    constants: dict[str, set[str]] = {t: set() for t in schema[relation]}
    for literal in facts + pos:
        name, args = _split(literal)
        for arg, t in zip(args, schema.get(name, [])):
            if t in constants:
                constants[t].add(arg)
    candidates = [
        c for c in itertools.product(*(sorted(constants[t]) for t in schema[relation]))
        if c not in exclude and len(set(c)) == len(c)
    ]
    if count < len(candidates):
        candidates = random.Random(seed).sample(candidates, count)
    return [f"{relation}({','.join(c)})." for c in candidates]
