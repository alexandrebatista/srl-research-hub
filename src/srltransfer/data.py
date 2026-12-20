"""Load the hub's relational datasets.

Each dataset lives in ``datasets/<name>/foldNN/`` as four BoostSRL files:
``facts.pl``, ``pos.pl``, ``neg.pl`` and ``modes.pl`` (see ``datasets/README.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[2] / "datasets"


@dataclass(frozen=True)
class Fold:
    """One fold of a dataset: labelled examples of ``target``, facts and modes.

    Every literal is a string ending in ``.``, as in the files.
    """

    dataset: str
    target: str
    pos: list[str]
    neg: list[str]
    facts: list[str]
    modes: list[str]


def list_folds(dataset: str, root: Path | None = None) -> list[int]:
    """Return the fold numbers available for ``dataset``."""
    directory = _dataset_dir(dataset, root)
    return sorted(int(p.name[4:]) for p in directory.glob("fold[0-9][0-9]"))


def load_fold(dataset: str, fold: int, root: Path | None = None) -> Fold:
    """Load fold ``fold`` of ``dataset``.

    ``root`` defaults to the hub's ``datasets/`` folder. Raises ``ValueError`` for an
    unknown dataset or fold.
    """
    directory = _dataset_dir(dataset, root) / f"fold{fold:02d}"
    if not directory.is_dir():
        raise ValueError(
            f"{dataset} has no fold {fold}; available: {list_folds(dataset, root)}"
        )
    pos = _read(directory / "pos.pl")
    if not pos:
        raise ValueError(f"{directory} has no positive examples, so its target is unknown")
    return Fold(
        dataset=dataset,
        target=_predicate(pos[0]),
        pos=pos,
        neg=_read(directory / "neg.pl"),
        facts=_read(directory / "facts.pl"),
        modes=_read(directory / "modes.pl"),
    )


def with_recursion(fold: Fold) -> Fold:
    """Return ``fold`` with a ``recursion_<target>`` copy of its positives.

    The copy is added as facts, with one mode per argument (that argument marked `` ` ``),
    so a tree can use other examples of the target, as UTIL-BRDN and Silva (2026) do for
    twitter, yeast and the NELL datasets. Apply it to the training and the test fold
    alike. Calling it twice changes nothing.
    """
    recursive = f"recursion_{fold.target}"
    facts = [f for f in fold.facts if _predicate(f) != recursive]
    modes = [m for m in fold.modes if _predicate(m) != recursive]
    extra_modes, extra_facts = recursion_parts(fold.target, modes, fold.pos)
    return Fold(fold.dataset, fold.target, fold.pos, fold.neg, facts + extra_facts, modes + extra_modes)


def merge_folds(folds: list[Fold]) -> Fold:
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


def recursion_parts(relation: str, modes: list[str], pos: list[str]) -> tuple[list[str], list[str]]:
    """Modes and facts of ``recursion_<relation>``, built from ``relation``'s first mode."""
    first = next((m for m in modes if _predicate(m) == relation), None)
    if first is None:
        raise ValueError(f"no mode for {relation}")
    types = [a.strip().lstrip("+-#`@") for a in first.split("(", 1)[1].rstrip(").").split(",")]
    new_modes = [
        f"recursion_{relation}("
        + ",".join(("`" if j == i else "+") + t for j, t in enumerate(types))
        + ")."
        for i in range(len(types))
    ]
    return new_modes, [f"recursion_{p}" for p in pos]


def _dataset_dir(dataset: str, root: Path | None) -> Path:
    root = root or DATASETS_DIR
    if not root.is_dir():
        raise ValueError(
            f"datasets folder {root} not found; install srltransfer from a clone with "
            "`pip install -e .` or pass root="
        )
    if "/" in dataset or "\\" in dataset or dataset.startswith("."):
        raise ValueError(f"invalid dataset name {dataset!r}")
    directory = root / dataset
    if not directory.is_dir():
        known = sorted(p.name for p in root.iterdir() if (p / "fold00").is_dir())
        raise ValueError(f"unknown dataset {dataset!r}; known: {', '.join(known)}")
    return directory


def _read(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _predicate(literal: str) -> str:
    return literal.split("(", 1)[0].strip()
