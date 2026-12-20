import math
import shutil

import pytest

from srltransfer import list_folds, load_fold, prune, treeboostler

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

NAN = float("nan")


def test_prune_drops_a_node_whose_true_branch_reached_no_example():
    nodes = {"": "a(A)", "false": "b(A)"}
    variances = {"": (NAN, 0.1), "false": (0.0, 0.0)}

    assert prune(nodes, variances) == {"": "b(A)"}


def test_prune_drops_a_node_whose_false_branch_reached_no_example():
    nodes = {"": "a(A)", "true": "b(A)", "true,false": "c(A)"}
    variances = {"": (0.0, NAN), "true": (0.0, 0.0), "true,false": (0.0, 0.0)}

    assert prune(nodes, variances) == {"": "b(A)", "false": "c(A)"}


def test_prune_turns_a_node_with_two_high_variance_leaves_into_a_leaf():
    nodes = {"": "a(A)", "true": "b(A)"}
    variances = {"": (0.0, 0.0), "true": (0.0025, 0.3)}

    assert prune(nodes, variances) == {"": "a(A)"}


def test_prune_keeps_a_node_with_a_low_variance_leaf():
    nodes = {"": "a(A)", "true": "b(A)"}
    variances = {"": (0.0, 0.0), "true": (0.0024, 0.3)}

    assert prune(nodes, variances) == nodes


def test_prune_can_remove_the_whole_tree():
    assert prune({"": "a(A)"}, {"": (0.1, 0.2)}) == {}


def test_prune_needs_every_node_variance():
    with pytest.raises(ValueError, match="true"):
        prune({"": "a(A)", "true": "b(A)"}, {"": (0.0, 0.0)})


def test_source_and_target_must_differ():
    with pytest.raises(ValueError, match="differ"):
        treeboostler("imdb", "imdb")


@needs_java
def test_maps_the_source_trees_and_tests_on_the_other_folds(tmp_path):
    results = treeboostler("imdb", "uwcse", n_trees=2, seed=1, work_dir=tmp_path)

    assert [r.train_fold for r in results] == list_folds("uwcse")
    first = results[0]
    others = [load_fold("uwcse", i) for i in list_folds("uwcse")[1:]]
    for evaluation in (first.parameter_learning, first.evaluation):
        assert len(evaluation.probabilities) == sum(len(f.pos) + len(f.neg) for f in others)
        assert load_fold("uwcse", 0).pos[0] not in evaluation.probabilities
    assert len(first.trees) == 2
    assert all("advisedby(" in tree and "workedunder" not in tree for tree in first.trees)


@needs_java
def test_engine_gets_the_source_trees_and_both_signatures(tmp_path):
    treeboostler("imdb", "uwcse", n_trees=1, seed=1, work_dir=tmp_path)

    refine = (tmp_path / "fold00" / "mapped" / "refine.txt").read_text().splitlines()
    assert refine[0].startswith("0;;workedunder(A, B) :- ")
    transfer = (tmp_path / "fold00" / "mapped" / "transfer.txt").read_text().splitlines()
    assert "source: workedunder(person,person)." in transfer
    assert "target: advisedby(person,person)." in transfer
    assert "setMap: workedunder(A,B)=advisedby(A,B)." in transfer
    assert "setParam: searchArgPermutation=true." in transfer


@needs_java
def test_revision_prunes_then_expands_every_leaf(tmp_path):
    treeboostler("imdb", "uwcse", n_trees=2, seed=1, work_dir=tmp_path)

    mapped = (tmp_path / "fold00" / "mapped" / "refine.txt").read_text().splitlines()
    candidate = (tmp_path / "fold00" / "revised" / "refine.txt").read_text().splitlines()
    assert 0 < len(candidate) < len(mapped)  # here pruning removes the deepest nodes
    assert all(line.endswith(";true;true") for line in candidate)
    assert candidate[0].startswith("0;;advisedby(A, B) :- ")


@needs_java
def test_revision_is_kept_if_training_cll_improves(tmp_path):
    results = treeboostler("imdb", "uwcse", n_trees=2, seed=1, work_dir=tmp_path)

    assert all(r.revised_training_cll > r.mapped_training_cll for r in results)
    assert all(r.revision_kept for r in results)
    assert results[0].evaluation != results[0].parameter_learning


@needs_java
def test_revision_is_dropped_if_training_cll_does_not_improve(tmp_path):
    # uwcse -> imdb is easy: revising gives the same training CLL, which is no gain.
    results = treeboostler("uwcse", "imdb", n_trees=2, seed=1, work_dir=tmp_path)

    mapped_trees = tmp_path / "fold00" / "mapped" / "train" / "models" / "bRDNs" / "Trees"
    assert all(r.revised_training_cll == r.mapped_training_cll for r in results)
    assert not any(r.revision_kept for r in results)
    assert all(r.evaluation == r.parameter_learning for r in results)
    assert results[0].trees == [(mapped_trees / f"workedunderTree{i}.tree").read_text() for i in range(2)]


@needs_java
def test_same_seed_gives_the_same_results(tmp_path):
    runs = [
        [(r.parameter_learning.auc_pr, r.evaluation.auc_pr) for r in
         treeboostler("imdb", "uwcse", n_trees=2, seed=3, work_dir=tmp_path / str(i))]
        for i in range(2)
    ]

    assert runs[0] == runs[1]
    assert all(not math.isnan(v) for pair in runs[0] for v in pair)
