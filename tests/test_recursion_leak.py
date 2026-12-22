import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from srltransfer import list_folds, load_fold, with_recursion
from srltransfer.engine import Evaluation

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "recursion_leak.py"
JOBS = ROOT / "experiments" / "recursion_leak.jobs"

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

sys.path.insert(0, str(SCRIPT.parent))  # as when the script runs: it imports records.py
spec = importlib.util.spec_from_file_location("recursion_leak", SCRIPT)
recursion_leak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recursion_leak)


def test_hiding_test_labels_drops_the_recursion_facts_and_keeps_their_modes():
    fold = with_recursion(load_fold("twitter", 1))

    hidden = recursion_leak.without_recursion_facts(fold)

    assert not any(f.startswith("recursion_") for f in hidden.facts)
    assert [f for f in fold.facts if not f.startswith("recursion_")] == hidden.facts
    assert hidden.modes == fold.modes
    assert (hidden.pos, hidden.neg) == (fold.pos, fold.neg)


def test_only_the_no_test_labels_variant_hides_the_test_labels():
    train, test = load_fold("twitter", 0), load_fold("twitter", 1)

    folds = recursion_leak.variants(train, test)

    def labels(fold):
        return [f for f in fold.facts if f.startswith("recursion_")]

    assert labels(folds["test_labels"][1]) == [f"recursion_{p}" for p in test.pos]
    assert labels(folds["no_test_labels"][1]) == []
    assert any(m.startswith("recursion_") for m in folds["no_test_labels"][1].modes)
    assert folds["test_labels"][0] == folds["no_test_labels"][0] == with_recursion(train)
    assert folds["no_recursion"] == (train, test)


def test_counts_only_recursion_literals_on_the_head_arguments():
    trees = [
        "(accounttype(A, B, 0.8) :- follows(U1, A), recursion_accounttype(U1, B)).\n"
        "(accounttype(A, B, 0.5) :- recursion_accounttype(A, B)).\n"
        "(accounttype(A, B, 0.4) :- recursion_accounttype(A,B), follows(A, _)).\n"
        "accounttype(_, _, 0.4) .\n",
    ]

    counts = recursion_leak.recursion_literals(trees, "accounttype")

    assert counts == {"literals": 3, "on_head": 2}


def test_nell_finances_loses_the_inverse_of_its_target():
    fold = recursion_leak.prepare("nell_finances", 0)

    assert not any(f.startswith("economicsectorcompany(") for f in fold.facts)
    assert not any(m.startswith("economicsectorcompany(") for m in fold.modes)
    assert fold.pos == load_fold("nell_finances", 0).pos


def test_other_datasets_are_loaded_as_they_are():
    assert recursion_leak.prepare("yeast", 1) == load_fold("yeast", 1)


def test_the_job_list_covers_every_training_fold_of_the_recursive_datasets():
    lines = [shlex.split(line) for line in JOBS.read_text().splitlines() if line.strip()]

    assert all(line[0] == "experiments/recursion_leak.py" for line in lines)
    jobs = {(dataset, int(fold), int(seed)) for _, dataset, fold, seed in lines}
    assert len(jobs) == len(lines)
    expected = {
        (dataset, fold, seed)
        for dataset in ("twitter", "yeast", "nell_sports", "nell_finances")
        for fold in list_folds(dataset)
        for seed in (1, 2, 3)
    }
    assert jobs == expected


VARIANTS = ("test_labels", "no_test_labels", "no_recursion")


def _run(cwd, *args, **env):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), **env),
    )


@needs_java
def test_one_job_records_all_that_is_needed_to_analyse_it_later(tmp_path):
    done = _run(tmp_path, "twitter", "0", "1", "--trees", "1", SRLTRANSFER_COMMIT="abc123")

    assert done.returncode == 0, done.stderr
    [report] = tmp_path.iterdir()
    assert report.name == "recursion-leak-twitter-fold00-seed1.json"
    result = json.loads(report.read_text())
    assert result["status"] == "done"
    assert (result["dataset"], result["train_fold"], result["test_folds"], result["seed"]) == ("twitter", 0, [1], 1)
    assert result["commit"] == "abc123"
    assert result["host"] and result["started"] <= result["updated"]
    test = load_fold("twitter", 1)
    train = load_fold("twitter", 0)
    assert result["train_size"] == {"pos": len(train.pos), "neg": len(train.neg), "facts": len(train.facts)}
    for variant in VARIANTS:
        record = result["variants"][variant]
        for metric in ("auc_pr", "auc_roc", "precision", "recall", "f1"):
            assert 0 <= record["metrics"][metric] <= 1
        assert {"cll", "threshold"} <= set(record["metrics"])
        assert record["evaluate_seconds"] > 0
        # Every test example with its label and score: any other metric can be computed later.
        rows = record["predictions"]
        assert [e for e, label, _ in rows if label == 1] == test.pos
        assert [e for e, label, _ in rows if label == 0] == test.neg
        assert all(0 <= p <= 1 for _, _, p in rows)
    for model in ("recursion", "plain"):
        record = result["models"][model]
        assert len(record["trees"]) == 1 and "accounttype(" in record["trees"][0]
        assert record["fit_seconds"] > 0
        assert record["parameters"]["n_trees"] == 1
        assert record["parameters"]["log_prior"] == -1.8
        assert record["parameters"]["seed"] == 1
        assert set(record["recursion_literals"]) == {"literals", "on_head"}
    assert result["models"]["plain"]["recursion_literals"]["literals"] == 0
    assert 10 < result["engine_peak_mb"] < 10_000


def _failing_engine(monkeypatch, error):
    """Make the second evaluation fail, after a stand-in for the first."""
    calls = []

    def fit(self, target):
        self.work_dir.mkdir(parents=True)
        (self.work_dir / "i.log").write_text("engine says why\n")
        self.trees = ["accounttype(_, _, 0.4) .\n"]
        return self

    def evaluate(self, test):
        calls.append(test)
        if len(calls) == 2:
            raise error
        return Evaluation(0.5, 0.5, -1.0, 0.5, 0.5, 0.5, 0.5, {e: 0.5 for e in test.pos + test.neg})

    monkeypatch.setattr(recursion_leak.RDNBoost, "fit", fit)
    monkeypatch.setattr(recursion_leak.RDNBoost, "evaluate", evaluate)


def test_a_failure_keeps_what_was_measured_before_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _failing_engine(monkeypatch, RuntimeError("BoostSRL failed (1)"))

    with pytest.raises(RuntimeError):
        recursion_leak.main(["twitter", "0", "1"])

    [report] = tmp_path.iterdir()
    result = json.loads(report.read_text())
    assert result["status"] == "failed"
    assert "BoostSRL failed" in result["error"]
    assert "engine says why" in result["engine_log_tail"]
    assert list(result["variants"]) == ["test_labels"]
    assert result["variants"]["test_labels"]["metrics"]["auc_pr"] == 0.5
    assert result["models"]["recursion"]["trees"]


def test_results_are_on_disk_before_the_job_ends(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    class Killed(BaseException):
        """Stands for a job that dies with no chance to write anything else."""

    _failing_engine(monkeypatch, Killed())
    original = recursion_leak.save

    def save(result, path):
        original(result, path)
        seen.append(json.loads(path.read_text()))

    monkeypatch.setattr(recursion_leak, "save", save)
    with pytest.raises(Killed):
        recursion_leak.main(["twitter", "0", "1"])

    assert [list(r["variants"]) for r in seen] == [[], [], ["test_labels"]]
    assert seen[-1]["status"] == "running"


@needs_java
def test_the_time_limit_stops_the_engine_and_is_recorded(tmp_path):
    done = _run(tmp_path, "twitter", "0", "1", "--max-hours", "0.0003")

    assert done.returncode != 0
    [report] = tmp_path.iterdir()
    result = json.loads(report.read_text())
    assert result["status"] == "failed"
    assert "time limit" in result["error"]
