import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from srltransfer import closed_world_folds, list_folds, load_mappings
from srltransfer.protocol import METHODS

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "run.py"

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")


def _run(cwd, *arguments):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments], cwd=cwd, capture_output=True, text=True,
        env=dict(os.environ, SRLTRANSFER_COMMIT="abc"), timeout=300,
    )


def _strict(path):
    def reject(constant):
        raise AssertionError(f"{constant} is not JSON")
    return json.loads(path.read_text(), parse_constant=reject)


@needs_java
def test_a_job_records_the_whole_experiment(tmp_path):
    done = _run(tmp_path, "treeboostler", "uwcse", "imdb", "2", "1", "--ratio", "3", "--trees", "1")

    assert done.returncode == 0, done.stderr
    [report] = tmp_path.iterdir()
    assert report.name == "run-treeboostler-imdb-uwcse-fold02-seed1-ratio3.0-trees1.json"
    result = _strict(report)
    folds = closed_world_folds("uwcse", ratio=3, seed=1)
    pos = [p for i, f in folds.items() if i != 2 for p in f.pos]
    assert result["status"] == "done"
    assert result["commit"] == "abc"
    assert (result["method"], result["source"], result["target"]) == ("treeboostler", "imdb", "uwcse")
    assert (result["train_fold"], result["seed"], result["settings"]["ratio"]) == (2, 1, 3.0)
    assert [e for e, label, _ in result["predictions"] if label] == pos
    assert len(result["predictions"]) == 4 * len(pos)
    assert result["test_size"]["neg"] == 3 * len(pos)
    assert result["test_ratio"] == 3
    assert 0 <= result["metrics"]["auc_pr"] <= 1 and "probabilities" not in result["metrics"]
    assert set(result["before_revision"]) == set(result["metrics"])
    assert len(result["trees"]) == 1
    assert result["seconds"] > 0 and 10 < result["engine_peak_mb"] < 10_000


@needs_java
def test_the_target_only_baseline_takes_no_source(tmp_path):
    done = _run(tmp_path, "rdnb", "twitter", "-", "0", "4", "--trees", "1", "--recursion")

    assert done.returncode == 0, done.stderr
    result = _strict(tmp_path / "run-rdnb-none-twitter-fold00-seed4-recursion-trees1.json")
    assert result["source"] is None and result["before_revision"] is None
    assert result["settings"]["recursion"] is True
    assert result["test_ratio"] == 2


@needs_java
def test_leaving_out_the_weights_of_gfl_is_an_option_of_the_job(tmp_path):
    done = _run(tmp_path, "gfl", "uwcse", "imdb", "0", "1", "--trees", "1", "--unweighted")

    assert done.returncode == 0, done.stderr
    result = _strict(tmp_path / "run-gfl-imdb-uwcse-fold00-seed1-trees1-unweighted.json")
    assert result["settings"]["unweighted"] is True
    assert sum(result["selection"]["kept"]) > 0


@needs_java
def test_gfl_without_selection_is_an_option_of_the_job(tmp_path):
    done = _run(tmp_path, "gfl", "uwcse", "imdb", "0", "1", "--trees", "1", "--beta", "1", "--unweighted")

    assert done.returncode == 0, done.stderr
    result = _strict(tmp_path / "run-gfl-imdb-uwcse-fold00-seed1-trees1-beta1.0-unweighted.json")
    selection = result["selection"]
    assert result["settings"]["beta"] == 1
    assert sum(selection["kept"]) == selection["pool_pos"] + selection["pool_neg"]


def test_recursion_of_the_gfl_scorer_reaches_the_experiment(tmp_path):
    # The run itself takes long, so ask for a combination that the experiment refuses.
    done = _run(tmp_path, "gfl", "yeast", "twitter", "0", "1", "--scorer-recursion")

    assert done.returncode != 0
    result = _strict(tmp_path / "run-gfl-twitter-yeast-fold00-seed1-scorerrecursion.json")
    assert "only for gfl with recursion" in result["error"]


def test_a_failure_is_recorded(tmp_path):
    done = _run(tmp_path, "utilbrdn", "uwcse", "imdb", "0", "1", "--mapping", "0")

    assert done.returncode != 0
    [report] = tmp_path.iterdir()
    result = _strict(report)
    assert result["status"] == "failed"
    assert "no mapping 0 from imdb to uwcse" in result["error"]


@needs_java
def test_the_time_limit_is_recorded_with_the_engine_log(tmp_path):
    done = _run(tmp_path, "rdnb", "uwcse", "-", "0", "1", "--max-hours", "0.0004")

    assert done.returncode != 0
    [report] = tmp_path.iterdir()
    result = _strict(report)
    assert result["status"] == "failed"
    assert "time limit" in result["error"]


def test_a_metric_the_engine_could_not_compute_is_null():
    sys.path.insert(0, str(SCRIPT.parent))
    from run import metrics
    from srltransfer import Evaluation

    assert metrics(Evaluation(0.5, 0.5, -1.0, math.nan, 0.5, 0.5, 0.5, {}))["precision"] is None


def test_the_seeds_pilot_covers_every_fold_with_ten_seeds():
    lines = (SCRIPT.parent / "seeds_pilot.jobs").read_text().splitlines()

    def variants(method, target):
        if method == "utilbrdn":  # each mapping alone: gfl is compared with their mean
            return [("--mapping", str(m.id)) for m in load_mappings("imdb", target)]
        return [(), ("--unweighted",)] if method == "gfl" else [()]

    jobs = {tuple(line.split()) for line in lines}
    assert len(jobs) == len(lines) == 1000
    assert jobs == {
        ("experiments/run.py", method, target, "-" if method == "rdnb" else "imdb", str(fold), str(seed), *options)
        for method in METHODS for target in ("uwcse", "cora") for options in variants(method, target)
        for fold in list_folds(target) for seed in range(1, 11)
    }
