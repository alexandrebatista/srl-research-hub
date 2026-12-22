"""Vocabulary mappings between domains, as stored in ``mappings/mappings.json``.

A mapping renames each source predicate to a target predicate (or drops it when it
maps to nothing) and each source type to a target type. The source predicate that maps
to the target's target predicate need not be the source's own target: in most stored
mappings it is another relation (for example imdb ``genre`` -> cora ``samevenue``).
``Mapping.translate_fold`` therefore re-targets the source fold before renaming it,
following the source preparation of Pereira (2024), UTIL-BRDN.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from srltransfer.data import Fold, _predicate, recursion_parts

MAPPINGS_FILE = Path(__file__).resolve().parents[2] / "mappings" / "mappings.json"


@dataclass(frozen=True)
class Mapping:
    id: int
    source: str
    target: str
    relations: dict[str, str | None]
    types: dict[str, str]

    def translate_fold(
        self,
        fold: Fold,
        target_predicate: str,
        *,
        neg_pos_ratio: float = 2,
        recursion: bool = False,
        seed: int = 0,
        prefix: str = "source",
        sample_negatives: Callable[[str, dict, list[str], list[str]], list[str]] | None = None,
    ) -> Fold:
        """Turn a source fold into training data in the target's vocabulary.

        1. The source relation mapped to ``target_predicate`` becomes the examples: its
           facts are the positives, and the fold's original positives become facts.
        2. With ``recursion``, a ``recursion_<relation>`` copy of the positives is added
           as facts, with its modes.
        3. Negatives are sampled, ``ceil(neg_pos_ratio * positives)`` of them, from the
           constants of the right types (closed world), seeded by ``seed``. Fewer are
           returned if 50 draws in a row hit an existing example. ``sample_negatives``
           replaces this step: it gets the relation, the argument types of every
           relation, the positives and the facts, and returns the negatives.
        4. Every literal is renamed by the mapping (unmapped ones are dropped), every
           constant gets ``prefix`` so it cannot clash with a target constant, and the
           modes get the target types.
        """
        if fold.dataset != self.source:
            raise ValueError(f"mapping {self.id} translates {self.source}, not {fold.dataset}")
        relation = self.source_relation_for(target_predicate)

        recursive = f"recursion_{fold.target}"
        facts = [f for f in fold.facts if _predicate(f) != recursive] + list(fold.pos)
        modes = [m for m in fold.modes if _predicate(m) != recursive]
        pos = [f for f in facts if _predicate(f) == relation]
        facts = [f for f in facts if _predicate(f) != relation]
        schema = _schema(modes)
        if relation not in schema:
            raise ValueError(f"{fold.dataset} has no mode for {relation}")
        if recursion:
            extra_modes, extra_facts = recursion_parts(relation, modes, pos)
            modes += extra_modes
            facts += extra_facts
        if sample_negatives is not None:
            neg = sample_negatives(relation, schema, pos, facts)
        else:
            neg = _sample_negatives(relation, schema, pos, facts, neg_pos_ratio, seed)

        return Fold(
            dataset=self.source,
            target=target_predicate,
            pos=self._rename(pos, prefix),
            neg=self._rename(neg, prefix),
            facts=self._rename(facts, prefix),
            modes=self._rename_modes(modes),
        )

    def source_relation_for(self, target_predicate: str) -> str:
        """Return the source relation this mapping sends to ``target_predicate``."""
        for name, mapped in self.relations.items():
            if mapped == target_predicate:
                return name
        raise ValueError(f"mapping {self.id} maps nothing to {target_predicate}")

    def _rename(self, literals: list[str], prefix: str) -> list[str]:
        out = []
        for literal in literals:
            name, args = _split(literal)
            new = self.relations.get(name)
            if new is not None:
                out.append(f"{new}({','.join(prefix + a for a in args)}).")
        return out

    def _rename_modes(self, modes: list[str]) -> list[str]:
        out = []
        for mode in modes:
            name, args = _split(mode)
            new = self.relations.get(name)
            if new is None:
                continue
            renamed = []
            for arg in args:
                marks = arg[: len(arg) - len(arg.lstrip("+-#`@"))]
                renamed.append(marks + self.types.get(arg[len(marks):], arg[len(marks):]))
            out.append(f"{new}({','.join(renamed)}).")
        return out


def load_mappings(source: str, target: str, path: Path | None = None) -> list[Mapping]:
    """Return the stored mappings from ``source`` to ``target``, in file order."""
    path = path or MAPPINGS_FILE
    if not path.is_file():
        raise ValueError(f"mappings file {path} not found; install srltransfer from a clone")
    entries = json.loads(path.read_text())
    found = [
        Mapping(
            id=e["id"],
            source=e["source"],
            target=e["target"],
            relations=e["relation_mapping"],
            types=e["term_type_mapping"],
        )
        for e in entries
        if e["source"] == source and e["target"] == target
    ]
    if not found:
        pairs = sorted({f"{e['source']}->{e['target']}" for e in entries})
        raise ValueError(f"no mappings from {source} to {target}; stored: {', '.join(pairs)}")
    return found


def _split(literal: str) -> tuple[str, list[str]]:
    name, _, rest = literal.strip().rstrip(".").partition("(")
    return name.strip(), [a.strip() for a in rest.rstrip(")").split(",")]


def _schema(modes: list[str]) -> dict[str, list[str]]:
    return {name: [a.lstrip("+-#`@") for a in args] for name, args in map(_split, modes)}


def _sample_negatives(relation, schema, pos, facts, ratio, seed, max_failures=50):
    types = schema[relation]
    constants: dict[str, set[str]] = {t: set() for t in types}
    for literal in facts + pos:
        name, args = _split(literal)
        for arg, t in zip(args, schema.get(name, [])):
            if t in constants:
                constants[t].add(arg)
    pools = {t: sorted(c) for t, c in constants.items()}
    if any(not pool for pool in pools.values()):
        return []
    rng = random.Random(seed)
    taken = {tuple(_split(p)[1]) for p in pos}
    negatives: list[tuple[str, ...]] = []
    failures = 0
    while len(negatives) < math.ceil(ratio * len(pos)) and failures < max_failures:
        sample = tuple(rng.choice(pools[t]) for t in types)
        if sample in taken:
            failures += 1
            continue
        taken.add(sample)
        negatives.append(sample)
        failures = 0
    return [f"{relation}({','.join(args)})." for args in negatives]
