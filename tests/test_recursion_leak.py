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

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "recursion_leak.py"
JOBS = ROOT / "experiments" / "recursion_leak.jobs"

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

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


@needs_java
def test_writes_the_three_variants_of_one_job(tmp_path):
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "twitter", "0", "1", "--trees", "1"],
        cwd=tmp_path, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
    )

    assert done.returncode == 0, done.stderr
    [report] = tmp_path.glob("*.json")
    assert report.name == "recursion-leak-twitter-fold00-seed1.json"
    result = json.loads(report.read_text())
    assert (result["dataset"], result["train_fold"], result["test_folds"], result["seed"]) == ("twitter", 0, [1], 1)
    for variant in ("test_labels", "no_test_labels", "no_recursion"):
        assert 0 <= result[variant]["auc_pr"] <= 1
        assert 0 <= result[variant]["auc_roc"] <= 1
    assert set(result["recursion_literals"]) == {"literals", "on_head"}
    assert sorted(p.name for p in tmp_path.iterdir()) == [report.name]
