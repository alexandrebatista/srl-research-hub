"""Boosted relational dependency networks (RDN-B) with weighted source examples.

``RDNBoost`` drives the BoostSRL engine shipped in ``jars/boostsrl.jar``. Trained on a
target fold alone, it is plain RDN-B. Given a translated source fold too, it learns
from both, each source example scaled by its weight, which is the building block of
the instance-based transfer methods.

The jar is built from https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost
(see ``jars/README.md``): BoostSRL with per-example domain and weight (Pereira, 2024)
and options for the initial log-prior and the random seed. Without ``seed`` runs on the
same input can differ, because the engine seeds itself from the clock.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from srltransfer.data import Fold

JARS = Path(__file__).resolve().parent / "jars"
BOOSTSRL_JAR = JARS / "boostsrl.jar"


@dataclass(frozen=True)
class Evaluation:
    """Metrics reported by the engine on a test fold, and each example's P(true)."""

    auc_pr: float
    auc_roc: float
    cll: float
    precision: float
    recall: float
    f1: float
    threshold: float
    probabilities: dict[str, float]


class RDNBoost:
    """RDN-B learner. Parameters follow BoostSRL's names and defaults used by the group.

    ``source_alpha``, ``target_alpha`` and ``alpha_from_tree`` set the alpha-fairness
    utility of Pereira (2024): from tree ``alpha_from_tree`` on, each example's gradient
    is multiplied by ``z ** (1 - alpha)`` of its domain. With both alphas at 1 (the
    default) the gradient is RDN-B's, scaled by the example weight.

    ``log_prior`` is every example's initial log-odds: -0.69 (the default) in Silva
    (2026), -1.8 in Pereira (2024) and BoostSRL. ``seed`` makes runs repeat exactly.
    """

    def __init__(
        self,
        *,
        n_trees: int = 10,
        node_size: int = 2,
        max_tree_depth: int = 3,
        neg_pos_ratio: float = 2,
        n_clauses: int = 8,
        n_cycles: int = 100,
        source_alpha: float = 1.0,
        target_alpha: float = 1.0,
        alpha_from_tree: int = 1,
        log_prior: float = -0.69,
        seed: int | None = None,
        work_dir: Path | str | None = None,
    ):
        if n_trees < 1:
            raise ValueError("n_trees must be at least 1")
        if source_alpha < 0 or target_alpha < 0:
            raise ValueError("alphas must be non-negative")
        self.n_trees = n_trees
        self.node_size = node_size
        self.max_tree_depth = max_tree_depth
        self.neg_pos_ratio = neg_pos_ratio
        self.n_clauses = n_clauses
        self.n_cycles = n_cycles
        self.source_alpha = source_alpha
        self.target_alpha = target_alpha
        self.alpha_from_tree = alpha_from_tree
        self.log_prior = log_prior
        self.seed = seed
        # Without work_dir, fit creates a temporary directory; the caller removes it.
        self.work_dir = Path(work_dir).resolve() if work_dir else None
        self.trees: list[str] = []
        self._target: str | None = None

    def fit(
        self,
        target: Fold,
        source: Fold | None = None,
        source_weights: Sequence[float] | None = None,
        example_weights: Mapping[str, float] | None = None,
    ) -> "RDNBoost":
        """Learn from ``target``, plus ``source`` (already translated) if given.

        Two kinds of weight, which the engine applies differently:

        - ``source_weights`` (Pereira, 2024) has one weight per source example,
          positives first, in fold order, and multiplies that example's gradient. It
          defaults to 1 for all; target examples weigh 1.
        - ``example_weights`` (Silva, 2026) maps training examples, written as in the
          folds, to their weight in each tree's regression fit (BoostSRL ``-weights``).
          Examples left out weigh 1. Weights must be at least 0.0001, the engine's
          minimum.
        """
        if self.work_dir is None:
            self.work_dir = Path(tempfile.mkdtemp(prefix="srltransfer-"))
        train = self.work_dir / "train"
        train.mkdir(parents=True, exist_ok=True)
        write_training_files(train, target, source, source_weights, self)
        weights_args: list[str] = []
        if example_weights:
            weights_file = train / "example_weights.txt"
            _write_example_weights(weights_file, example_weights, target, source)
            weights_args = ["-weights", str(weights_file)]
        run_engine(
            BOOSTSRL_JAR, self.work_dir, "-l", "-train", str(train), "-target", target.target,
            "-trees", str(self.n_trees), "-negPosRatio", str(self.neg_pos_ratio),
            # Without utilRdn the engine ignores the alphas and the example weights.
            "-rdnVersion", "utilRdn",
            "-sourceUtilityAlpha", str(self.source_alpha),
            "-targetUtilityAlpha", str(self.target_alpha),
            "-utilityAlphaSetIter", str(self.alpha_from_tree),
            "-logPrior", str(self.log_prior),
            *(["-seed", str(self.seed)] if self.seed is not None else []),
            *weights_args,
        )
        tree_dir = train / "models" / "bRDNs" / "Trees"
        self.trees = [
            (tree_dir / f"{target.target}Tree{i}.tree").read_text() for i in range(self.n_trees)
        ]
        self._target = target.target
        return self

    def evaluate(self, test: Fold) -> Evaluation:
        """Run inference on ``test`` and return the engine's metrics."""
        if self._target is None:
            raise RuntimeError("call fit before evaluate")
        if test.target != self._target:
            raise ValueError(f"model predicts {self._target}, test fold has {test.target}")
        return evaluate_model(
            BOOSTSRL_JAR, self.work_dir, self.work_dir / "train" / "models", test,
            self.n_trees, _background(self, test.modes),
        )

def run_engine(jar: Path, work_dir: Path, *args: str) -> str:
    """Run a BoostSRL ``jar`` in ``work_dir``; save and return its log.

    The log goes to ``<first option>.log`` in ``work_dir``. Raises ``RuntimeError`` if
    the engine exits with an error.
    """
    done = subprocess.run(
        ["java", "-Duser.language=en", "-Duser.country=US", "-jar", str(jar), *args],
        cwd=work_dir, capture_output=True, text=True,
    )
    log = done.stdout + done.stderr
    (work_dir / f"{args[0].lstrip('-')}.log").write_text(log)
    if done.returncode != 0:
        raise RuntimeError(f"BoostSRL failed ({done.returncode}); see {work_dir}")
    return log


def evaluate_model(
    jar: Path,
    work_dir: Path,
    model_dir: Path,
    test: Fold,
    n_trees: int,
    background: list[str],
    name: str = "test",
) -> Evaluation:
    """Run inference with the model in ``model_dir`` on ``test``; return the metrics.

    The test files go to ``work_dir/<name>/<name>_*.txt`` (the engine names them after
    their folder), and the log to ``work_dir/i.log``. Raises ``RuntimeError`` if the
    engine reports no AUC, which it does when its AUC calculator fails.
    """
    directory = work_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / f"{name}_pos.txt", test.pos)
    _write(directory / f"{name}_neg.txt", test.neg)
    _write(directory / f"{name}_facts.txt", test.facts)
    _write(directory / f"{name}_bk.txt", background)
    # The engine calls the AUC calculator with a command line that is split at spaces, so
    # the test folder and the calculator, copied here, are given relative to work_dir.
    shutil.copy(JARS / "auc.jar", work_dir)
    log = run_engine(
        jar, work_dir, "-i", "-test", name, "-model", str(model_dir),
        "-target", test.target, "-trees", str(n_trees), "-aucJarPath", ".",
    )
    auc_pr, auc_roc = _metric(log, "AUC PR"), _metric(log, "AUC ROC")
    if math.isnan(auc_pr) or math.isnan(auc_roc):
        raise RuntimeError(f"BoostSRL could not compute the AUC; see {work_dir / 'i.log'}")
    return Evaluation(
        auc_pr=auc_pr,
        auc_roc=auc_roc,
        cll=_metric(log, "CLL"),
        precision=_metric(log, "Precision"),
        recall=_metric(log, "Recall"),
        f1=_metric(log, "F1"),
        threshold=_metric(log, "threshold"),
        probabilities=_read_probabilities(directory / f"results_{test.target}.db"),
    )


def write_training_files(
    directory: Path,
    target: Fold,
    source: Fold | None,
    source_weights: Sequence[float] | None,
    model: RDNBoost,
) -> None:
    """Write BoostSRL's ``train_*`` files, every example tagged with domain and weight."""
    pos = [_instance("targetDomain", 1.0, lit) for lit in target.pos]
    neg = [_instance("targetDomain", 1.0, lit) for lit in target.neg]
    facts = list(target.facts)
    if source is not None:
        if source.target != target.target:
            raise ValueError(
                f"source target predicate {source.target} is not {target.target}; "
                "translate the source fold first"
            )
        n = len(source.pos) + len(source.neg)
        weights = [1.0] * n if source_weights is None else [float(w) for w in source_weights]
        if len(weights) != n:
            raise ValueError(f"got {len(weights)} source weights for {n} source examples")
        if any(w < 0 for w in weights):
            raise ValueError("source weights must be non-negative")
        examples = [(lit, True) for lit in source.pos] + [(lit, False) for lit in source.neg]
        for (lit, is_pos), w in zip(examples, weights):
            (pos if is_pos else neg).append(_instance("sourceDomain", w, lit))
        facts += source.facts
    _write(directory / "train_pos.txt", pos)
    _write(directory / "train_neg.txt", neg)
    _write(directory / "train_facts.txt", facts)
    _write(directory / "train_bk.txt", _background(model, target.modes))


def _write_example_weights(
    path: Path, weights: Mapping[str, float], target: Fold, source: Fold | None
) -> None:
    """Write ``literal weight`` lines for the engine, after checking every entry."""
    examples = set(target.pos) | set(target.neg)
    if source is not None:
        examples |= set(source.pos) | set(source.neg)
    lines = []
    for literal, weight in weights.items():
        if literal not in examples:
            raise ValueError(f"{literal} is not a training example")
        if not weight >= 0.0001:
            raise ValueError(f"weight {weight} of {literal} is below the engine minimum 0.0001")
        lines.append(f"{literal.rstrip('.')} {float(weight)}")
    _write(path, lines)


def _instance(domain: str, weight: float, literal: str) -> str:
    return f"instance({domain},{weight},{literal.rstrip('.')})."


def _background(model: RDNBoost, modes: list[str]) -> list[str]:
    return [
        f"setParam: nodeSize={model.node_size}.",
        f"setParam: maxTreeDepth={model.max_tree_depth}.",
        f"setParam: numOfClauses={model.n_clauses}.",
        f"setParam: numOfCycles={model.n_cycles}.",
        "usePrologVariables: true.",
        *(f"mode: {m}" for m in modes),
    ]


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("".join(line + "\n" for line in lines))


def _metric(log: str, name: str) -> float:
    """Return the last value printed as ``<name> = <value>``; raise if there is none."""
    found = re.findall(rf"{re.escape(name)}\s*=\s*(\S+)", log)
    if not found:
        raise RuntimeError(f"BoostSRL log has no {name} value")
    return float(found[-1].rstrip(".,"))


def _read_probabilities(path: Path) -> dict[str, float]:
    """Map each test literal, written as in the fold, to P(true).

    The engine writes ``lit P(true)`` for positives and ``!lit P(false)`` for negatives.
    ``1 - P(false)`` differs from ``P(true)`` in the last digits, which would break the
    ties between examples that end in the same leaves, so both are rounded.
    """
    out = {}
    for line in path.read_text().splitlines():
        literal, _, value = line.strip().rpartition(" ")
        if not literal:
            continue
        p = float(value)
        negative = literal.startswith("!")
        key = literal.lstrip("!").replace(" ", "") + "."
        out[key] = round(1.0 - p if negative else p, 12)
    return out
