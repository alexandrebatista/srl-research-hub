import math
import shutil

import pytest

from srltransfer import Embeddings, list_folds, load_embeddings, load_fold, map_predicates, transboostler
from srltransfer.engine import JARS
from srltransfer.treeboostler import _Engine, _refine_file, _Trees

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

# Two-dimensional toy vectors: easy to compute distances by hand.
TOY = Embeddings(
    tokens={
        "actor": ["actor"], "director": ["director"], "movie": ["movie"],
        "student": ["student"], "professor": ["professor"], "publication": ["publication"],
        "advisedby": ["advise", "by"], "unknown": ["zzz"],
    },
    vectors={
        "actor": [1.0, 0.0], "director": [0.0, 1.0], "movie": [5.0, 5.0],
        "student": [1.0, 0.1], "professor": [0.1, 1.0], "publication": [4.0, 5.0],
        "advise": [2.0, 2.0], "by": [0.0, 0.0],
    },
)


def test_maps_each_source_predicate_to_the_closest_target_of_the_same_arity():
    mapping = map_predicates(
        ["director(person)", "actor(person)", "movie(movie,person)"],
        ["student(person)", "professor(person)", "publication(title,person)"],
        embeddings=TOY,
    )

    assert mapping == {
        "director(person)": "professor(person)",
        "actor(person)": "student(person)",
        "movie(movie,person)": "publication(title,person)",
    }


def test_only_targets_of_the_same_arity_are_candidates():
    # student would be closest, but it takes two arguments.
    mapping = map_predicates(["actor(person)"], ["student(person,course)", "publication(person)"], embeddings=TOY)

    assert mapping == {"actor(person)": "publication(person)"}


def test_a_target_is_used_once_so_later_sources_take_the_next_closest():
    mapping = map_predicates(["actor(person)", "director(person)"], ["student(person)"], embeddings=TOY)

    assert mapping == {"actor(person)": "student(person)", "director(person)": None}


def test_order_decides_who_gets_a_contested_target():
    mapping = map_predicates(
        ["director(person)", "actor(person)"], ["student(person)"], embeddings=TOY
    )

    assert mapping == {"director(person)": "student(person)", "actor(person)": None}


def test_a_repeated_source_is_mapped_once():
    mapping = map_predicates(
        ["actor(person)", "actor(person)"], ["student(person)", "professor(person)"], embeddings=TOY
    )

    assert mapping == {"actor(person)": "student(person)"}


def test_ties_go_to_the_alphabetically_first_target():
    toy = Embeddings(tokens={"a": ["x"], "b": ["y"], "c": ["y"]}, vectors={"x": [0.0], "y": [1.0]})

    assert map_predicates(["a(t)"], ["c(t)", "b(t)"], embeddings=toy) == {"a(t)": "b(t)"}


def test_euclidean_pads_names_of_different_lengths_as_the_original_does():
    # advisedby has words [advise, by]; actor has [actor]. The original lines up
    # source + target words ([actor, advise, by]) and gives each side zeros where a
    # word is not its own, so the distance is |actor| + |advise| + |by| apart.
    toy = Embeddings(
        tokens={"actor": ["actor"], "advisedby": ["advise", "by"], "far": ["far"]},
        vectors={"actor": [1.0, 0.0], "advise": [2.0, 2.0], "by": [0.0, 0.0], "far": [3.5, 0.0]},
    )
    # distance(actor, advisedby) = sqrt(1 + 8 + 0) = 3; distance(actor, far) = 2.5
    assert map_predicates(["actor(p)"], ["advisedby(p)", "far(p)"], embeddings=toy) == {"actor(p)": "far(p)"}
    toy.vectors["far"] = [4.5, 0.0]  # now 3.5 > 3
    assert map_predicates(["actor(p)"], ["advisedby(p)", "far(p)"], embeddings=toy) == {"actor(p)": "advisedby(p)"}


def test_words_without_a_vector_count_as_zeros_in_euclidean():
    toy = Embeddings(
        tokens={"unknown": ["zzz"], "near": ["n"], "far": ["f"]},
        vectors={"n": [0.1, 0.0], "f": [3.0, 3.0]},
    )

    assert map_predicates(["unknown(p)"], ["far(p)", "near(p)"], embeddings=toy) == {"unknown(p)": "near(p)"}


def test_a_predicate_without_tokens_is_reported():
    with pytest.raises(ValueError, match="nosuch"):
        map_predicates(["nosuch(person)"], ["student(person)"], embeddings=TOY)


def test_the_hub_embeddings_cover_every_dataset_predicate():
    embeddings = load_embeddings()
    from srltransfer import load_fold

    for dataset in ["cora", "imdb", "nell_finances", "nell_sports", "twitter", "uwcse", "yeast"]:
        for mode in load_fold(dataset, 0).modes:
            name = mode.split("(")[0]
            assert name in embeddings.tokens, name
    assert embeddings.tokens["workedunder"] == ["work", "under"]
    assert all(len(v) == 300 for v in embeddings.vectors.values())
    assert not any(math.isnan(x) for v in embeddings.vectors.values() for x in v)


@needs_java
def test_maps_by_similarity_then_revises_on_each_fold(tmp_path):
    results = transboostler("imdb", "uwcse", n_trees=2, seed=1, work_dir=tmp_path)

    assert [r.train_fold for r in results] == list_folds("uwcse")
    transfer = (tmp_path / "fold00" / "mapped" / "transfer.txt").read_text().splitlines()
    assert "director(person): professor(person)" in transfer
    assert "setMap:workedunder(A,B),advisedby(A,B)" in transfer
    assert "setParam:N=1." in transfer
    assert all("advisedby(" in tree and "workedunder" not in tree for tree in results[0].trees)


@needs_java
def test_same_seed_gives_the_same_results(tmp_path):
    runs = [
        [(r.parameter_learning.auc_pr, r.evaluation.auc_pr) for r in
         transboostler("imdb", "uwcse", n_trees=2, seed=3, work_dir=tmp_path / str(i))]
        for i in range(2)
    ]

    assert runs[0] == runs[1]


@needs_java
@pytest.mark.parametrize("jar", ["boostsrl-transfer.jar", "boostsrl-transboostler.jar"])
def test_a_tree_pruned_to_a_leaf_is_learned_from_scratch(tmp_path, jar):
    # TransBoostler's engine crashed on a tree missing from the refine file.
    trees = _Trees("advisedby(A, B)", [{}, {"": "professor(B)"}])

    model = _Engine(JARS / jar, 2, seed=1).train(
        tmp_path, load_fold("uwcse", 0), refine=_refine_file(trees, expand_all=True)
    )

    assert model.trees.nodes[0]
    assert model.trees.nodes[1][""] == "professor(B)"
