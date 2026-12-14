"""Rebuild the dataset folds from the raw files in ``datasets/raw/``.

Follows the preprocessing of UTIL-BRDN (Pereira, 2024), which descends from TreeBoostler
(Santos et al., 2020). ``datasets/raw/README.md`` describes the sources and each step.
"""

from __future__ import annotations

import csv
import random
import re
from collections.abc import Iterator
from pathlib import Path

from srltransfer.data import DATASETS_DIR, Fold, _predicate, _read, load_fold

SEED = 441773  # the seed of UTIL-BRDN's preprocessing
NEG_PER_POS = 2
NELL_FOLDS = 3

# One literal of a raw fold: relation, arguments, and whether it is a negative example.
Literal = tuple[str, tuple[str, ...], bool]


def build_folds(dataset: str, root: Path | None = None) -> list[Fold]:
    """Rebuild every fold of ``dataset`` from its raw file, in order.

    Facts and positives equal the stored folds. So do the negatives of cora, imdb and
    uwcse, which come from the raw file. The other datasets have none there: they are
    sampled, and the original sampling depended on Python's set order, so they follow the
    same rule as the stored ones but are different examples.

    The vocabulary (``modes.pl``) was written by hand, so it is read from the stored
    folds; raw relations without a mode are dropped. ``root`` is the datasets folder.
    """
    root = root or DATASETS_DIR
    readers = {
        "cora": lambda raw: _read_models(raw / "coralearn.pl"),
        "imdb": lambda raw: _read_models(raw / "imdb.pl"),
        "uwcse": lambda raw: _read_areas(raw / "uwcselearn.pl"),
        "twitter": lambda raw: _read_dbs(raw / "twitter"),
        "yeast": lambda raw: _read_dbs(raw / "yeast"),
        "nell_finances": lambda raw: [list(_read_nell(raw / "nell" / "NELL.finances.08m.1115.small.csv"))],
        "nell_sports": lambda raw: [list(_read_nell(raw / "nell" / "NELL.sports.08m.1070.small.csv"))],
    }
    if dataset not in readers:
        raise ValueError(f"no raw data for {dataset!r}; known: {', '.join(sorted(readers))}")
    stored = load_fold(dataset, 0, root)
    raw = root / "raw"
    if not raw.is_dir():
        raise ValueError(f"raw data folder {raw} not found")
    folds = [_to_fold(dataset, stored, literals) for literals in readers[dataset](raw)]
    return _split(folds[0]) if dataset.startswith("nell") else folds


def _to_fold(dataset: str, stored: Fold, literals: list[Literal]) -> Fold:
    known = {_predicate(mode) for mode in stored.modes}
    positives: dict[str, list[tuple[str, ...]]] = {}
    negatives = []
    for relation, args, negative in literals:
        if negative and relation == stored.target:
            negatives.append(args)
        elif not negative and relation in known:
            positives.setdefault(relation, []).append(args)
    pos = positives.pop(stored.target)
    negatives = negatives or _candidate_negatives(pos)
    random.Random(SEED).shuffle(negatives)
    return Fold(
        dataset=dataset,
        target=stored.target,
        pos=_literals(stored.target, pos),
        neg=_literals(stored.target, negatives[: NEG_PER_POS * len(pos)]),
        facts=[lit for relation, rows in positives.items() for lit in _literals(relation, rows)],
        modes=stored.modes,
    )


def _candidate_negatives(pos: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Pair each positive's first argument with every constant it is not related to.

    The constants include first arguments, whatever their type, which is why many of
    these negatives are type-invalid. Kept as it is to match the stored folds.
    """
    related: dict[str, set[str]] = {}
    for first, second in pos:
        related.setdefault(first, set()).add(second)
    constants = sorted({arg for args in pos for arg in args})
    return [(first, c) for first, _ in pos for c in constants if c not in related[first]]


def _split(fold: Fold) -> list[Fold]:
    """Split NELL's single example set into folds that all share the same facts."""
    rng = random.Random(SEED)
    pos, neg = list(fold.pos), list(fold.neg)
    rng.shuffle(pos)
    rng.shuffle(neg)
    p, n = len(pos) // NELL_FOLDS, len(neg) // NELL_FOLDS
    return [
        Fold(
            fold.dataset, fold.target, pos[i * p : (i + 1) * p], neg[i * n : (i + 1) * n],
            fold.facts, fold.modes,
        )
        for i in range(NELL_FOLDS)
    ]


def _parse_prolog(line: str) -> Literal | None:
    """Parse ``relation(args).`` or ``neg(relation(args)).``; None for anything else."""
    match = re.fullmatch(r"(neg\()?(\w+)\(([\w, ]+)\)(?(1)\))\.", line)
    if not match:
        return None
    return _clean(match[2]), tuple(map(_clean, match[3].split(","))), bool(match[1])


def _read_models(path: Path) -> list[list[Literal]]:
    """One fold per ``begin(model(...))`` block."""
    folds: list[list[Literal]] = []
    for line in _read(path):
        if re.fullmatch(r"begin\(model\(\w*\)\)\.", line):
            folds.append([])
        elif folds and (literal := _parse_prolog(line)):
            folds[-1].append(literal)
    return folds


def _read_areas(path: Path) -> list[list[Literal]]:
    """One fold per research area, which is the first argument of every uwcse literal."""
    folds: dict[str, list[Literal]] = {}
    for relation, args, negative in filter(None, map(_parse_prolog, _read(path))):
        folds.setdefault(args[0], []).append((relation, args[1:], negative))
    return list(folds.values())


def _read_dbs(directory: Path) -> list[list[Literal]]:
    """One fold per Alchemy ``.db`` file."""
    folds = []
    paths = sorted(directory.glob("*.db"))
    if not paths:
        raise ValueError(f"no raw .db files in {directory}")
    for path in paths:
        matches = (re.fullmatch(r'(\w+)\(([\w, "-]+)\)', line.lower()) for line in _read(path))
        folds.append(
            [(_clean(m[1]), tuple(map(_clean, m[2].split(","))), False) for m in matches if m]
        )
    return folds


def _read_nell(path: Path) -> Iterator[Literal]:
    """Rows hold ``concept:<type>:<name>``; names keep only their letters."""
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            relation = row["Relation"].split(":")[1]
            names = [row[column].split(":")[2] for column in ("Entity", "Value")]
            relation, first, second = (re.sub("[^a-z]", "", x.lower()) for x in (relation, *names))
            if relation and first and second:
                yield relation, (first, second), False


def _clean(text: str) -> str:
    return re.sub(r'[ _"-]', "", text)


def _literals(relation: str, rows: list[tuple[str, ...]]) -> list[str]:
    return [f"{relation}({','.join(args)})." for args in rows]
