"""SMART-TL (Luca, 2026): rank candidate source datasets for a target before transferring.

Each source gets an RDN-B model trained on one of its folds; the model's probabilities on
another fold are the source distribution P_S. The target, with no model yet, is
propositionalized: each example becomes the set of features of its bottom clause, and a
Bernoulli Naive Bayes trained on one target fold gives the probabilities of another
fold's examples, the target distribution P_T. Both are turned into histograms with the
same bins, and the sources are ranked by KL(P_S || P_T), lowest first (Luca, 2026,
Algorithms 4.1 and 4.2).

Settings follow the thesis (Chapters 4 to 6): bottom clauses of one layer with recall 1,
features either the clause's literals (``"bcp"``) or its groups of literals linked by new
variables (``"semi_prop"``, semi-propositionalization), RDN-B with the settings of the
transfer experiments (10 trees, depth 3, 8 leaves, 2 literals per node, 2 negatives per
positive, initial potential -1.8), histograms with as many bins as the smaller sample and
a smoothing term of 1e-10. Where the thesis and its code
(https://github.com/ThaisLuca/semi-propositionalization) differ, the module follows the
thesis; ``works/smart-tl.md`` lists the differences.
"""

from __future__ import annotations

import itertools
import math
import re
import tempfile
from pathlib import Path

from srltransfer.data import Fold, _predicate, list_folds, load_fold, with_recursion
from srltransfer.engine import RDNBoost

PROPOSITIONALIZATIONS = ("bcp", "semi_prop")

# Naive Bayes smoothing and KL smoothing, from the thesis's code and text.
NB_ALPHA = 0.08
EPSILON = 1e-10

# Datasets whose RDN-B models use recursion on the target, as in the transfer methods.
RECURSIVE = frozenset({"twitter", "yeast"})


def smart_tl(
    target: str,
    sources: list[str],
    *,
    propositionalization: str = "semi_prop",
    train_fold: int | None = None,
    test_fold: int | None = None,
    n_trees: int = 10,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[tuple[str, float]]:
    """Rank ``sources`` for transfer to ``target``: ``(source, KL)`` pairs, lowest KL first.

    Every dataset, source or target, learns on ``train_fold`` and is scored on
    ``test_fold`` (default: its first and second folds). The source models are RDN-B
    with ``n_trees`` trees; their work files go to ``work_dir/<source>/``.
    """
    if target in sources:
        raise ValueError("the target cannot be one of its own sources")
    root = Path(work_dir).resolve() if work_dir else Path(tempfile.mkdtemp(prefix="srltransfer-"))
    p_target = target_distribution(
        target, train_fold=train_fold, test_fold=test_fold, propositionalization=propositionalization
    )
    ranking = []
    for source in sources:
        p_source = source_distribution(
            source, train_fold=train_fold, test_fold=test_fold, n_trees=n_trees, seed=seed,
            work_dir=root / source,
        )
        ranking.append((source, kl_divergence(p_source, p_target)))
    return sorted(ranking, key=lambda pair: (pair[1], pair[0]))


def source_distribution(
    source: str,
    *,
    train_fold: int | None = None,
    test_fold: int | None = None,
    n_trees: int = 10,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[float]:
    """P(true) of each example of ``test_fold``, from RDN-B trained on ``train_fold``."""
    train, test = (_fold(source, i) for i in _folds(source, train_fold, test_fold))
    model = RDNBoost(n_trees=n_trees, log_prior=-1.8, seed=seed, work_dir=work_dir).fit(train)
    probabilities = model.evaluate(test).probabilities
    return [probabilities[e] for e in dict.fromkeys([*test.pos, *test.neg])]


def target_distribution(
    target: str,
    *,
    train_fold: int | None = None,
    test_fold: int | None = None,
    propositionalization: str = "semi_prop",
) -> list[float]:
    """P(true) of each example of ``test_fold`` (positives first), from Naive Bayes.

    Every example of both folds is turned into features with its own fold's facts; the
    features of both folds make one vocabulary, but only ``train_fold`` trains the model.
    """
    if propositionalization not in PROPOSITIONALIZATIONS:
        raise ValueError(
            f"propositionalization must be one of {PROPOSITIONALIZATIONS}, not {propositionalization!r}"
        )
    train, test = (load_fold(target, i) for i in _folds(target, train_fold, test_fold))
    arity = _arity(next(m for m in train.modes if _predicate(m) == train.target))

    def features(fold: Fold, examples: list[str]) -> list[set[str]]:
        clauses = _bottom_clauses(examples, fold.modes, fold.facts)
        if propositionalization == "bcp":
            return [set(c) for c in clauses]
        return [set(semi_prop_features(c, arity)) for c in clauses]

    x_train = features(train, train.pos) + features(train, train.neg)
    y_train = [1] * len(train.pos) + [0] * len(train.neg)
    x_test = features(test, test.pos) + features(test, test.neg)
    vocabulary = sorted(set().union(*x_train, *x_test))
    return _bernoulli_naive_bayes(x_train, y_train, x_test, vocabulary)


def bottom_clause(example: str, modes: list[str], facts: list[str]) -> list[str]:
    """The body of ``example``'s bottom clause, one layer deep with recall 1, sorted.

    The head's constants are typed by the example's mode and named A, B, ... For each
    other mode, in order, and each way of filling its ``+`` arguments with head
    constants of the right type, the first fact that matches gives one literal: its
    ``-`` arguments become new variables (from the letter after the head's: C, D, ... for
    a binary head, even if a head constant repeats), or the variable a constant of the
    same type already has. Terms found in this layer are not used as inputs.
    """
    return _bottom_clauses([example], modes, facts)[0]


def _bottom_clauses(examples: list[str], modes: list[str], facts: list[str]) -> list[list[str]]:
    """``bottom_clause`` of each example, indexing the facts once."""
    by_predicate: dict[str, list[list[str]]] = {}
    for fact in facts:
        predicate, args = _atom(fact)
        by_predicate.setdefault(predicate, []).append(args)
    body_modes = []  # (predicate, arguments, input positions, first fact per input)
    for mode in dict.fromkeys(modes):
        predicate, arguments = _predicate(mode), _arguments(mode)
        inputs = [k for k, (marker, _) in enumerate(arguments) if marker == "+"]
        first: dict[tuple[str, ...], list[str]] = {}  # recall 1
        for args in by_predicate.get(predicate, []):
            if len(args) == len(arguments):
                first.setdefault(tuple(args[k] for k in inputs), args)
        body_modes.append((predicate, arguments, inputs, first))

    clauses = []
    for example in examples:
        name, constants = _atom(example)
        head_mode = next((m for m in modes if _predicate(m) == name), None)
        if head_mode is None:
            raise ValueError(f"no mode for the example's predicate {name}")
        terms: dict[tuple[str, str], str] = {}
        for constant, (_, type_) in zip(constants, _arguments(head_mode)):
            terms.setdefault((constant, type_), _variable(len(terms)))
        head_terms = dict(terms)
        # New variables start after the head's letters even when a head constant repeats,
        # so the first `arity` letters always belong to the head (semi_prop_features).
        n_variables = len(constants)
        body = []
        for predicate, arguments, inputs, first in body_modes:
            if predicate == name or predicate.startswith("recursion_"):
                continue
            choices = [[c for (c, t) in head_terms if t == arguments[k][1]] for k in inputs]
            for binding in itertools.product(*choices):
                fact = first.get(binding)
                if fact is None:
                    continue
                variables = []
                for constant, (_, type_) in zip(fact, arguments):
                    if (constant, type_) not in terms:
                        terms[(constant, type_)] = _variable(n_variables)
                        n_variables += 1
                    variables.append(terms[(constant, type_)])
                body.append(f"{predicate}({','.join(variables)})")
        clauses.append(sorted(dict.fromkeys(body)))
    return clauses


def semi_prop_features(body: list[str], arity: int) -> list[str]:
    """Group a bottom clause's literals into semi-propositional features, as the original does.

    Passes over the literals left: a pass starts a group at the first literal and adds
    every literal whose variables are all head variables (the first ``arity`` letters)
    or that shares a new variable with the group, then the group closes at the end of
    the pass. Each group is one feature, its literals joined by commas.
    """
    head = {_variable(k) for k in range(arity)}
    literals = list(body)
    groups, group, local, i = [], [], set(), 0
    while i < len(literals):
        variables = _atom(literals[i])[1]
        new = [v for v in variables if v not in head]
        if all(v in head for v in variables) or (not local and not group) or any(v in local for v in new):
            group.append(literals.pop(i))
            local |= set(new)
        else:
            i += 1
        if i >= len(literals):
            groups.append(",".join(group))
            group, local, i = [], set(), 0
    return groups


def kl_divergence(p_source: list[float], p_target: list[float]) -> float:
    """KL(P_S || P_T) between two samples of probabilities (Luca, 2026, Section 4.4).

    Each sample becomes a density histogram on [0, 1] with as many equal bins as the
    smaller sample has values (the same bins for both, as ``numpy.histogram`` with
    ``range=(0, 1)`` and ``density=True``); 1e-10 is added to every density.
    """
    if not p_source or not p_target:
        raise ValueError("cannot compare an empty sample")
    n_bins = min(len(p_source), len(p_target))
    p = [d + EPSILON for d in _density(p_source, n_bins)]
    q = [d + EPSILON for d in _density(p_target, n_bins)]
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def _density(values: list[float], n_bins: int) -> list[float]:
    """``numpy.histogram(values, bins=n_bins, range=(0, 1), density=True)[0]``."""
    edges = [k * (1.0 / n_bins) for k in range(n_bins)] + [1.0]
    counts = [0] * n_bins
    for x in values:
        if not 0 <= x <= 1:
            raise ValueError(f"probability out of [0, 1]: {x}")
        k = min(int(x * n_bins), n_bins - 1)
        if x < edges[k]:
            k -= 1
        elif x >= edges[k + 1] and k != n_bins - 1:
            k += 1
        counts[k] += 1
    return [c / (edges[k + 1] - edges[k]) / len(values) for k, c in enumerate(counts)]


def _bernoulli_naive_bayes(
    x_train: list[set[str]], y_train: list[int], x_test: list[set[str]], vocabulary: list[str]
) -> list[float]:
    """P(y = 1) of each test example under Bernoulli Naive Bayes (scikit-learn's ``BernoulliNB``)."""
    counts = {c: y_train.count(c) for c in (0, 1)}
    if not counts[0] or not counts[1]:
        raise ValueError("the training fold needs positive and negative examples")
    present = {c: {f: 0 for f in vocabulary} for c in (0, 1)}
    for x, y in zip(x_train, y_train):
        for f in x:
            present[y][f] += 1
    log_p, log_not_p, base = {}, {}, {}
    for c in (0, 1):
        log_p[c], log_not_p[c] = {}, {}
        for f in vocabulary:
            p = (present[c][f] + NB_ALPHA) / (counts[c] + 2 * NB_ALPHA)
            log_p[c][f], log_not_p[c][f] = math.log(p), math.log(1 - p)
        base[c] = math.log(counts[c] / len(y_train)) + sum(log_not_p[c].values())
    probabilities = []
    for x in x_test:
        joint = {c: base[c] + sum(log_p[c][f] - log_not_p[c][f] for f in x) for c in (0, 1)}
        top = max(joint.values())
        probabilities.append(math.exp(joint[1] - top) / sum(math.exp(v - top) for v in joint.values()))
    return probabilities


def _folds(dataset: str, train_fold: int | None, test_fold: int | None) -> tuple[int, int]:
    folds = list_folds(dataset)
    train = folds[0] if train_fold is None else train_fold
    test = next(f for f in folds if f != train) if test_fold is None else test_fold
    if train == test:
        raise ValueError("train and test folds must differ")
    return train, test


def _fold(dataset: str, i: int) -> Fold:
    fold = load_fold(dataset, i)
    return with_recursion(fold) if dataset in RECURSIVE else fold


def _atom(text: str) -> tuple[str, list[str]]:
    match = re.fullmatch(r"\s*(\w+)\((.*)\)\s*\.?\s*", text)
    if match is None:
        raise ValueError(f"not an atom: {text!r}")
    return match.group(1), [a.strip() for a in match.group(2).split(",")]


def _arguments(mode: str) -> list[tuple[str, str]]:
    """``[(marker, type), ...]`` of a mode such as ``movie(-movie,+person).``"""
    return [(a[0], a[1:]) if a[:1] in "+-#`" else ("+", a) for a in _atom(mode)[1]]


def _arity(mode: str) -> int:
    return len(_atom(mode)[1])


def _variable(k: int) -> str:
    """A, B, ..., Z, A1, B1, ..."""
    return chr(ord("A") + k % 26) + (str(k // 26) if k >= 26 else "")
