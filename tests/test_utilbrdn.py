import shutil

import pytest

from srltransfer import list_folds, load_fold, load_mappings, util_brdn

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")


@needs_java
def test_trains_on_each_fold_and_tests_on_the_others(tmp_path):
    mapping = load_mappings("imdb", "uwcse")[4]

    results = util_brdn("uwcse", mapping, n_trees=2, seed=1, work_dir=tmp_path)

    assert [r.train_fold for r in results] == list_folds("uwcse")
    first = results[0].evaluation.probabilities
    others = [load_fold("uwcse", i) for i in list_folds("uwcse")[1:]]
    assert len(first) == sum(len(f.pos) + len(f.neg) for f in others)
    assert load_fold("uwcse", 0).pos[0] not in first


@needs_java
def test_without_a_mapping_it_is_the_rdnb_baseline(tmp_path):
    results = util_brdn("uwcse", None, n_trees=1, seed=1, work_dir=tmp_path)

    assert len(results) == len(list_folds("uwcse"))
    assert all(0.0 <= r.evaluation.auc_pr <= 1.0 for r in results)


@needs_java
def test_recursive_targets_get_recursion(tmp_path):
    util_brdn("twitter", None, n_trees=1, seed=1, work_dir=tmp_path)

    bk = (tmp_path / "fold00" / "train" / "train_bk.txt").read_text()
    assert "recursion_accounttype" in bk


@needs_java
def test_same_seed_gives_the_same_results(tmp_path):
    mapping = load_mappings("imdb", "uwcse")[4]
    runs = [
        [r.evaluation.auc_pr for r in util_brdn("uwcse", mapping, n_trees=2, seed=3, work_dir=tmp_path / str(i))]
        for i in range(2)
    ]

    assert runs[0] == runs[1]


def test_mapping_must_reach_the_target():
    with pytest.raises(ValueError, match="cora"):
        util_brdn("uwcse", load_mappings("imdb", "cora")[0])


@needs_java
def test_same_seed_repeats_on_a_recursive_target(tmp_path):
    mapping = load_mappings("twitter", "yeast")[4]
    runs = [
        [r.evaluation.probabilities for r in util_brdn("yeast", mapping, n_trees=3, seed=5, work_dir=tmp_path / str(i))]
        for i in range(2)
    ]

    assert runs[0] == runs[1]
