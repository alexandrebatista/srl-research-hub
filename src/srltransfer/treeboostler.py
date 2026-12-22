"""TreeBoostler (Santos, 2019; Santos et al., 2020): model-based transfer for RDN-B.

1. Learn RDN-B trees on the whole source dataset.
2. Map and learn parameters: the engine walks the source trees node by node, searches
   the legal mappings of each node's predicates to target predicates, keeps the one with
   the best split (weighted variance) and relearns the leaf values on the target fold.
   This is TreeBoostler* in the papers.
3. Revise once: prune the mapped trees (``prune``), let the engine expand every leaf of
   what is left, and keep the revised model only if its CLL on the training fold is
   higher than the mapped model's.

Steps 2 and 3 need the ``-transfer`` and ``-refine`` options of Rodrigo Azevedo Santos'
engine, shipped as ``jars/boostsrl-transfer.jar`` (see ``jars/README.md``). The rest
follows the paper's code (https://github.com/MeLLL-UFF/TreeBoostler): 10 trees of depth
3 with at most 8 leaves and 2 literals per node, 2 negatives per positive in training,
every argument permutation searched, no source predicate left unmapped on purpose
(``searchEmpty=false``) and no two source predicates mapped to the same target
predicate. The model trains on one target fold and is tested on the other folds, once
per fold, as in the paper.
"""

from __future__ import annotations

import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from srltransfer.data import Fold, _predicate, list_folds, load_fold, merge_folds, with_recursion
from srltransfer.engine import JARS, Evaluation, _write, evaluate_model, run_engine

TRANSFER_JAR = JARS / "boostsrl-transfer.jar"

# A pruned node becomes a leaf when both its branches have at least this variance:
# BoostSRL's default for deciding that a node is a good enough leaf.
VARIANCE_THRESHOLD = 0.0025


@dataclass(frozen=True)
class TreeBoostlerFoldResult:
    """The model trained on target fold ``train_fold``, tested on the other folds.

    ``parameter_learning`` is the mapped model before revision (TreeBoostler*), and
    ``evaluation`` the final one (TreeBoostler): the revised model if
    ``revision_kept``, else the mapped model again. ``trees`` are the final model's
    trees, as the engine writes them.
    """

    train_fold: int
    parameter_learning: Evaluation
    evaluation: Evaluation
    mapped_training_cll: float
    revised_training_cll: float
    revision_kept: bool
    trees: list[str]


def treeboostler(
    source: str,
    target: str,
    *,
    n_trees: int = 10,
    seed: int | None = None,
    work_dir: Path | str | None = None,
) -> list[TreeBoostlerFoldResult]:
    """Transfer from dataset ``source`` to dataset ``target``, once per target fold.

    The source model predicts the source dataset's target predicate and is mapped to
    the target dataset's target predicate, with the same argument order. ``seed`` fixes
    the engine's random choices. Files go to ``work_dir`` (a temporary directory when not
    given): ``source/`` for the source model and, per fold, ``foldNN/mapped/`` and
    ``foldNN/revised/``.
    """
    return map_and_revise(
        *load_pair(source, target), search_transfer_file,
        jar=TRANSFER_JAR, n_trees=n_trees, seed=seed, work_dir=work_dir,
    )


def load_pair(
    source: str, target: str, recursive: frozenset[str] = frozenset()
) -> tuple[Fold, dict[int, Fold]]:
    """The whole source dataset as one fold, and the target's folds by number.

    Datasets in ``recursive`` get their ``recursion_<target>`` facts and modes
    (``with_recursion``), as a source and as a target.
    """
    if source == target:
        raise ValueError("source and target datasets must differ")

    def folds(dataset):
        loaded = {i: load_fold(dataset, i) for i in list_folds(dataset)}
        return {i: with_recursion(f) for i, f in loaded.items()} if dataset in recursive else loaded

    return merge_folds(list(folds(source).values())), folds(target)


def map_and_revise(
    source: Fold,
    folds: dict[int, Fold],
    transfer_file: Callable[[Fold, Fold, "_Trees"], list[str]],
    *,
    jar: Path,
    n_trees: int,
    seed: int | None,
    work_dir: Path | str | None,
    train_folds: list[int] | None = None,
) -> list[TreeBoostlerFoldResult]:
    """TreeBoostler's pipeline with a given engine ``jar`` and ``-transfer`` file.

    Learns from ``source`` once, then trains on each of the target's ``folds`` in
    ``train_folds`` (all by default) and tests on the others.
    ``transfer_file(source_fold, target_fold, source_trees)`` writes the engine's
    ``-transfer`` lines; TransBoostler (Luca et al., 2021–2024) reuses the pipeline with
    its own mapping and engine.
    """
    if n_trees < 1:
        raise ValueError("n_trees must be at least 1")
    root = Path(work_dir).resolve() if work_dir else Path(tempfile.mkdtemp(prefix="srltransfer-"))
    engine = _Engine(jar, n_trees, seed)

    source_model = engine.train(root / "source", source)
    transfer = transfer_file(source, next(iter(folds.values())), source_model.trees)

    results = []
    for i in folds if train_folds is None else train_folds:
        train = folds[i]
        test = merge_folds([f for j, f in folds.items() if j != i])
        mapped = engine.train(
            root / f"fold{i:02d}" / "mapped", train,
            refine=_refine_file(source_model.trees),
            transfer=transfer,
        )
        mapped_cll = engine.evaluate(mapped, train, "score").cll
        mapped_eval = engine.evaluate(mapped, test, "test")

        pruned = [prune(t, v) for t, v in zip(mapped.trees, mapped.variances)]
        candidate = _refine_file(_Trees(mapped.trees.head, pruned), expand_all=True)
        if not candidate:  # pruning removed every tree: expand the unpruned ones
            candidate = _refine_file(mapped.trees, expand_all=True)
        revised = engine.train(root / f"fold{i:02d}" / "revised", train, refine=candidate)
        revised_cll = engine.evaluate(revised, train, "score").cll

        kept = revised_cll > mapped_cll
        final = revised if kept else mapped
        results.append(TreeBoostlerFoldResult(
            train_fold=i,
            parameter_learning=mapped_eval,
            evaluation=engine.evaluate(revised, test, "test") if kept else mapped_eval,
            mapped_training_cll=mapped_cll,
            revised_training_cll=revised_cll,
            revision_kept=kept,
            trees=final.tree_files,
        ))
    return results


def prune(nodes: dict[str, str], variances: dict[str, tuple[float, float]]) -> dict[str, str]:
    """Generalize one tree before revision, as TreeBoostler does.

    A tree is a map from each inner node's path (``""`` for the root, then
    ``"true,false"`` and so on) to its literals; ``variances`` gives, per node, the
    variance of the examples reaching its true and its false branch (NaN when none
    does). From the leaves up:

    - a node whose true (false) branch reached no example is replaced by its false
      (true) branch;
    - a node whose two branches are leaves, both with variance at least 0.0025, becomes
      a leaf.

    Returns the pruned tree, ``{}`` if only a leaf is left.
    """
    def walk(path: str):
        if path not in nodes:
            return None
        if path not in variances:
            raise ValueError(f"no variance for node {path!r}")
        true_child, false_child = walk(_child(path, "true")), walk(_child(path, "false"))
        true_var, false_var = variances[path]
        if math.isnan(true_var):
            return false_child
        if math.isnan(false_var):
            return true_child
        if (true_child is None and false_child is None
                and true_var >= VARIANCE_THRESHOLD and false_var >= VARIANCE_THRESHOLD):
            return None
        return (nodes[path], true_child, false_child)

    out: dict[str, str] = {}

    def flatten(path: str, node) -> None:
        if node is not None:
            out[path] = node[0]
            flatten(_child(path, "true"), node[1])
            flatten(_child(path, "false"), node[2])

    flatten("", walk(""))
    return out


@dataclass(frozen=True)
class _Trees:
    """A boosted model's structure: the head literal and each tree's inner nodes."""

    head: str
    nodes: list[dict[str, str]]

    def __iter__(self):
        return iter(self.nodes)


@dataclass(frozen=True)
class _Model:
    model_dir: Path
    work_dir: Path
    trees: _Trees
    variances: list[dict[str, tuple[float, float]]]
    tree_files: list[str]


class _Engine:
    """A BoostSRL jar with ``-transfer`` and ``-refine``, run with TreeBoostler's settings."""

    def __init__(self, jar: Path, n_trees: int, seed: int | None):
        self.jar = jar
        self.n_trees = n_trees
        self.seed = seed

    def train(
        self,
        work_dir: Path,
        fold: Fold,
        *,
        refine: list[str] | None = None,
        transfer: list[str] | None = None,
    ) -> _Model:
        train = work_dir / "train"
        train.mkdir(parents=True, exist_ok=True)
        _write(train / "train_pos.txt", fold.pos)
        _write(train / "train_neg.txt", fold.neg)
        _write(train / "train_facts.txt", fold.facts)
        _write(train / "train_bk.txt", _background(fold.modes))
        options = []
        for name, lines in (("refine", refine), ("transfer", transfer)):
            if lines:
                _write(work_dir / f"{name}.txt", lines)
                options += [f"-{name}", str(work_dir / f"{name}.txt")]
        run_engine(
            self.jar, work_dir, "-l", "-train", str(train), "-target", fold.target,
            "-trees", str(self.n_trees), "-negPosRatio", "2", *options,
            *(["-seed", str(self.seed)] if self.seed is not None else []),
        )
        models = train / "models"
        theory = (models / "WILLtheories" / f"{fold.target}_learnedWILLregressionTrees.txt").read_text()
        return _Model(
            model_dir=models,
            work_dir=work_dir,
            trees=_parse_trees(theory, self.n_trees),
            variances=_parse_variances((train / "train_learn_dribble.txt").read_text(), self.n_trees),
            tree_files=[
                (models / "bRDNs" / "Trees" / f"{fold.target}Tree{i}.tree").read_text()
                for i in range(self.n_trees)
            ],
        )

    def evaluate(self, model: _Model, fold: Fold, name: str) -> Evaluation:
        return evaluate_model(
            self.jar, model.work_dir, model.model_dir, fold, self.n_trees,
            _background(fold.modes), name,
        )


def _background(modes: list[str]) -> list[str]:
    return [
        "setParam: maxTreeDepth=3.",
        "setParam: nodeSize=2.",
        "setParam: numOfClauses=8.",
        *(f"mode: {m}" for m in modes),
    ]


def search_transfer_file(source: Fold, target: Fold, _trees: "_Trees") -> list[str]:
    """The ``-transfer`` file that lets the engine search the mapping, as TreeBoostler does:
    both signatures and the target mapping."""
    def signatures(modes):
        return list(dict.fromkeys(re.sub(r"[+\-`#@\s]", "", m) for m in modes))

    def variables(fold):
        mode = next(m for m in fold.modes if _predicate(m) == fold.target)
        arity = mode.count(",") + 1
        return ",".join(chr(ord("A") + k) for k in range(arity))

    return [
        *(f"source: {s}" for s in signatures(source.modes)),
        *(f"target: {s}" for s in signatures(target.modes)),
        f"setMap: {source.target}({variables(source)})={target.target}({variables(target)}).",
        "setParam: searchArgPermutation=true.",
        "setParam: searchEmpty=false.",
        "setParam: allowSameTargetMap=false.",
    ]


def _refine_file(trees: _Trees, *, expand_all: bool = False) -> list[str]:
    """The engine's ``-refine`` file: one ``tree;path;node;expandTrue;expandFalse`` line per node.

    The engine keeps each listed node and relearns the leaf values; it learns a new
    subtree under a branch marked ``true`` that has no listed node. A tree with no node
    gets an empty root, and the engine learns it from scratch (TransBoostler's engine
    fails if the tree is missing). Without any node the list is empty.
    """
    if not any(trees):
        return []
    lines = []
    for t, nodes in enumerate(trees):
        if not nodes:
            lines.append(f"{t};;;true;true")
        for path, literals in nodes.items():
            node = f"{trees.head} :- {literals}." if path == "" else f"{literals}."
            expand = [
                "true" if expand_all or _child(path, branch) in nodes else "false"
                for branch in ("true", "false")
            ]
            lines.append(";".join([str(t), path, node, *expand]))
    return lines


def _parse_trees(theory: str, n_trees: int) -> _Trees:
    """Read each tree's inner nodes from the engine's WILL-produced trees."""
    head = re.search(r"% FOR (\w+\([^)]*\)):", theory)
    if head is None:
        raise RuntimeError("engine output has no tree")
    trees = []
    for i in range(1, n_trees + 1):
        block = re.search(rf"WILL-Produced Tree #{i} .*?\n(.*?)% Clauses:", theory, re.S)
        if block is None:
            raise RuntimeError(f"engine output has no tree #{i}")
        nodes, path, pending = {}, [], []
        for line in block.group(1).splitlines():
            if "return" in line:
                if pending:
                    path = pending.pop()
            elif (match := re.search(r"if \( (.*) \)\s*$", line)):
                nodes[",".join(path)] = match.group(1)
                pending.append(path + ["false"])
                path = path + ["true"]
        trees.append(nodes)
    return _Trees(head.group(1), trees)


def _parse_variances(dribble: str, n_trees: int) -> list[dict[str, tuple[float, float]]]:
    """Read each node's true- and false-branch variance from the engine's training log."""
    out: list[dict[str, tuple[float, float]]] = [{} for _ in range(n_trees)]
    pattern = r"% Path: (\d+);([\w,]*)\nComparing variance: (\S+) .*\nComparing variance: (\S+) "
    for tree, path, true_var, false_var in re.findall(pattern, dribble):
        out[int(tree)][path] = (float(true_var), float(false_var))
    return out


def _child(path: str, branch: str) -> str:
    return f"{path},{branch}" if path else branch
