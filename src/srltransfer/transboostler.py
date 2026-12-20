"""TransBoostler (Luca et al., 2021–2024): TreeBoostler with a word-embedding mapping.

TreeBoostler's pipeline (``treeboostler.map_and_revise``: learn source trees, map them
and relearn their leaves on a target fold, revise once) with another mapping step. Each
predicate name is turned into words (``workedunder`` -> work, under) and each word into
its fastText vector, pre-trained on Wikipedia. Walking the source trees in order, each
source predicate goes to the closest target predicate of the same arity that no earlier
source predicate took (``map_predicates``). The engine is Thais Luca's BoostSRL, which
applies a given mapping instead of searching for one (``jars/boostsrl-transboostler.jar``,
see ``jars/README.md``).

The words and vectors of every predicate of the hub's datasets are stored in
``embeddings/fasttext-wiki-en.json``, made by ``embeddings/build.py`` with the original
preprocessing, so this module needs neither the 6.6 GB vector file nor any NLP library.

Settings follow the paper's code (https://github.com/MeLLL-UFF/TransBoostler): fastText,
Euclidean distance (the best setting in Luca et al., 2024), one target per source
predicate, every argument permutation searched, and recursion on twitter and yeast. The
other similarity measures are not implemented; see ``works/transboostler.md``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from srltransfer.data import Fold, _predicate
from srltransfer.engine import JARS
from srltransfer.treeboostler import TreeBoostlerFoldResult, _Trees, map_and_revise

TRANSBOOSTLER_JAR = JARS / "boostsrl-transboostler.jar"
EMBEDDINGS_FILE = Path(__file__).resolve().parents[2] / "embeddings" / "fasttext-wiki-en.json"

# Datasets learned with recursion on their target, as TransBoostler's code does.
RECURSIVE = frozenset({"twitter", "yeast"})


@dataclass(frozen=True)
class Embeddings:
    """Each predicate name's words, and each word's vector (words with no vector left out)."""

    tokens: dict[str, list[str]]
    vectors: dict[str, list[float]]


def load_embeddings(path: Path | str | None = None) -> Embeddings:
    """Read the stored words and vectors (``embeddings/fasttext-wiki-en.json`` by default)."""
    data = json.loads(Path(path or EMBEDDINGS_FILE).read_text())
    return Embeddings(tokens=data["tokens"], vectors=data["vectors"])


def transboostler(
    source: str,
    target: str,
    *,
    n_trees: int = 10,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[TreeBoostlerFoldResult]:
    """Transfer from dataset ``source`` to dataset ``target``, once per target fold.

    Results are as in ``treeboostler``. The engine's ``-transfer`` file goes to
    ``foldNN/mapped/``.
    """
    embeddings = load_embeddings()

    def transfer_file(source_fold: Fold, target_fold: Fold, trees: _Trees) -> list[str]:
        return _transfer_file(source_fold, target_fold, trees, embeddings)

    return map_and_revise(
        source, target, transfer_file, jar=TRANSBOOSTLER_JAR, n_trees=n_trees, seed=seed,
        work_dir=work_dir, recursive=RECURSIVE,
    )


def _transfer_file(
    source_fold: Fold, target_fold: Fold, trees: _Trees, embeddings: Embeddings
) -> list[str]:
    """The engine's ``-transfer`` file: each source predicate's target, then the settings."""
    # The original keeps only each node's first predicate.
    firsts = [literals.split("(")[0].strip() for nodes in trees for literals in nodes.values()]
    sources = [_signature(source_fold.modes, name) for name in firsts if "recursion" not in name]
    targets = list(dict.fromkeys(
        _signature(target_fold.modes, _predicate(m)) for m in target_fold.modes
        if _predicate(m) != target_fold.target and "recursion_" not in m
    ))
    mapping = map_predicates(sources, targets, embeddings=embeddings)
    arity = _signature(source_fold.modes, source_fold.target).count(",") + 1
    variables = ",".join(chr(ord("A") + k) for k in range(arity))
    lines = [f"{s}: {t}" if t else f"{s}:" for s, t in mapping.items()]
    if target_fold.dataset in RECURSIVE:
        lines.append(f"recursion_{source_fold.target}(A,B): recursion_{target_fold.target}(A,B)")
    return lines + [
        f"setMap:{source_fold.target}({variables}),{target_fold.target}({variables})",
        "setParam:searchArgPermutation=true.",
        "setParam:searchEmpty=false.",
        "setParam:allowSameTargetMap=false.",
        "setParam:N=1.",
    ]


def map_predicates(
    sources: list[str],
    targets: list[str],
    *,
    embeddings: Embeddings | None = None,
) -> dict[str, str | None]:
    """Map source predicates to target predicates, in the order given.

    Predicates are written with their types, ``movie(movie,person)``. Each source
    predicate, once, gets the target predicate of the same arity at the smallest
    Euclidean distance that no earlier source predicate took, or ``None`` if none is
    left. Ties go to the alphabetically first target. As in TransBoostler's code, the
    vectors of a name's words are concatenated, missing words as zeros; when the two
    names have different numbers of words, both are laid over the source words followed
    by the target words, each side zero where a word is not its own, before concatenating.
    """
    embeddings = embeddings or load_embeddings()
    for predicate in [*sources, *targets]:
        if _name(predicate) not in embeddings.tokens:
            raise ValueError(f"no stored words for predicate {_name(predicate)!r}")

    mapping: dict[str, str | None] = {}
    taken: set[str] = set()
    for source in sources:
        if source in mapping:
            continue
        candidates = sorted(
            (_euclidean(embeddings, _name(source), _name(target)), target)
            for target in targets if _arity(source) == _arity(target)
        )
        mapping[source] = next((t for _, t in candidates if _name(t) not in taken), None)
        if mapping[source] is not None:
            taken.add(_name(mapping[source]))
    return mapping


def _euclidean(embeddings: Embeddings, source: str, target: str) -> float:
    source_words, target_words = embeddings.tokens[source], embeddings.tokens[target]
    dimension = len(next(iter(embeddings.vectors.values())))
    zero = [0.0] * dimension

    def vector(word):
        return embeddings.vectors.get(word.lower().strip(), zero)

    if len(source_words) == len(target_words):
        a = [x for w in source_words for x in vector(w)]
        b = [x for w in target_words for x in vector(w)]
    else:
        words = source_words + target_words
        a = [x for w in words for x in (vector(w) if w in source_words else zero)]
        b = [x for w in words for x in (vector(w) if w in target_words else zero)]
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _signature(modes: list[str], name: str) -> str:
    """``name(type,...)`` from the first mode of ``name``, without mode markers."""
    mode = next((m for m in modes if _predicate(m) == name), None)
    if mode is None:
        raise ValueError(f"no mode for {name}")
    return re.sub(r"[+\-`#@\s.]", "", mode)


def _name(predicate: str) -> str:
    return predicate.split("(")[0].strip()


def _arity(predicate: str) -> int:
    return predicate.count(",") + 1
