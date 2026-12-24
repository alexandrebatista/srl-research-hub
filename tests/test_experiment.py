import itertools
import math
import shutil

import pytest

from srltransfer import RDNBoost, closed_world_folds, experiment, list_folds, load_fold, load_mappings
from srltransfer import protocol
from srltransfer.data import merge_folds

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

# Argument types of each target, and where the constants of each type appear.
UWCSE_PEOPLE = {  # predicate -> positions holding a person
    "professor": [0], "student": [0], "advisedby": [0, 1], "tempadvisedby": [0, 1], "ta": [1],
    "hasposition": [0], "publication": [1], "inphase": [0], "yearsinprogram": [0],
    "projectmember": [1], "sameperson": [0, 1],
}


def _parts(literal):
    name, _, rest = literal.rstrip(".").partition("(")
    return name, rest.rstrip(")").split(",")


def _people(fold):
    return {
        _parts(lit)[1][k]
        for lit in fold.facts + fold.pos for k in UWCSE_PEOPLE.get(_parts(lit)[0], [])
    }


def test_negatives_are_every_type_valid_pair_that_is_not_positive_in_any_fold():
    positives = {p for i in list_folds("uwcse") for p in load_fold("uwcse", i).pos}

    folds = closed_world_folds("uwcse", ratio=10_000)

    for i, fold in folds.items():
        expected = {
            f"advisedby({a},{b})." for a, b in itertools.product(_people(load_fold("uwcse", i)), repeat=2)
            if a != b
        } - positives
        assert set(fold.neg) == expected
        assert len(fold.neg) == len(expected)
        assert (fold.pos, fold.facts) == (load_fold("uwcse", i).pos, load_fold("uwcse", i).facts)


def test_a_positive_of_another_fold_is_never_a_negative():
    # NELL folds share their facts, so another fold's positive is a candidate in this one.
    positives = {p for i in list_folds("nell_sports") for p in load_fold("nell_sports", i).pos}

    folds = closed_world_folds("nell_sports", ratio=10_000)

    assert all(not positives & set(f.neg) for f in folds.values())
    assert [len(f.neg) for f in folds.values()] == [28822, 27282, 30515]


def test_the_ratio_sets_how_many_negatives_are_sampled():
    folds = closed_world_folds("yeast", ratio=3, seed=1)

    assert [len(f.neg) for f in folds.values()] == [3 * len(f.pos) for f in folds.values()]
    assert all(len(set(f.neg)) == len(f.neg) for f in folds.values())


def test_all_candidates_are_taken_when_the_ratio_asks_for_more():
    assert [len(f.neg) for f in closed_world_folds("twitter", ratio=10).values()] == [252, 312]


def test_the_sample_depends_only_on_dataset_ratio_and_seed():
    first = closed_world_folds("imdb", ratio=2, seed=1)

    assert closed_world_folds("imdb", ratio=2, seed=1) == first
    assert closed_world_folds("imdb", ratio=2, seed=2)[0].neg != first[0].neg


def test_repeated_positives_count_once():
    fold = closed_world_folds("cora", ratio=1)[0]

    assert len(load_fold("cora", 0).pos) == 368
    assert len(fold.pos) == len(set(fold.pos)) == len(fold.neg) == 359


def test_nell_finances_loses_the_inverse_of_its_target():
    for fold in closed_world_folds("nell_finances", ratio=1).values():
        assert not any(x.startswith("economicsectorcompany(") for x in fold.facts + fold.modes)


def test_a_ratio_must_be_positive():
    with pytest.raises(ValueError, match="ratio"):
        closed_world_folds("imdb", ratio=0)


@needs_java
@pytest.mark.parametrize("method, source", [
    ("rdnb", None), ("treeboostler", "imdb"), ("transboostler", "imdb"), ("utilbrdn", "imdb"),
    ("gfl", "imdb"),
])
def test_every_method_trains_on_one_fold_and_is_tested_on_the_same_examples(tmp_path, method, source):
    result = experiment(method, "uwcse", source, train_fold=2, seed=1, ratio=3, n_trees=1, work_dir=tmp_path)

    folds = closed_world_folds("uwcse", ratio=3, seed=1)
    others = merge_folds([f for i, f in folds.items() if i != 2])
    assert result.train == folds[2]
    assert result.test == others
    assert set(result.evaluation.probabilities) == {*others.pos, *others.neg}
    assert 0 <= result.evaluation.auc_pr <= 1
    assert len(result.trees) == 1 and "advisedby(" in result.trees[0]
    assert (result.before_revision is not None) == (method in ("treeboostler", "transboostler"))
    assert (result.selection is not None) == (method == "gfl")


@needs_java
@pytest.mark.parametrize("method, source", [
    ("rdnb", None), ("treeboostler", "yeast"), ("transboostler", "yeast"), ("utilbrdn", "yeast"),
])
@pytest.mark.parametrize("recursion", [False, True])
def test_recursion_is_the_same_choice_for_every_method(tmp_path, method, source, recursion):
    result = experiment(method, "twitter", source, train_fold=0, seed=1, ratio=1, n_trees=1,
                        recursion=recursion, work_dir=tmp_path)

    for fold in (result.train, result.test):
        assert any(x.startswith("recursion_accounttype(") for x in fold.facts) == recursion
    written = [p.read_text() for p in tmp_path.rglob("*_bk.txt")] + [p.read_text() for p in tmp_path.rglob("*_facts.txt")]
    assert written and any("recursion_" in text for text in written) == recursion


@needs_java
@pytest.mark.parametrize("recursion", [False, True])
def test_recursion_is_the_same_choice_for_gfl(tmp_path, monkeypatch, recursion):
    # Two small mappings: all five take ten minutes.
    small = [m for m in load_mappings("twitter", "yeast") if m.id in (10, 13)]
    monkeypatch.setattr(protocol, "load_mappings", lambda source, target: small)

    result = experiment("gfl", "yeast", "twitter", train_fold=0, seed=1, ratio=1, n_trees=1,
                        recursion=recursion, work_dir=tmp_path)

    for fold in (result.train, result.test):
        assert any(x.startswith("recursion_proteinclass(") for x in fold.facts) == recursion
    model = tmp_path / "model"
    written = [p.read_text() for p in [*model.rglob("*_bk.txt"), *model.rglob("*_facts.txt")]]
    assert written and any("recursion_" in text for text in written) == recursion


@needs_java
@pytest.mark.parametrize("scorer_recursion", [False, True])
def test_recursion_of_the_gfl_scorer_is_a_separate_choice(tmp_path, monkeypatch, scorer_recursion):
    small = [m for m in load_mappings("twitter", "yeast") if m.id in (10, 13)]
    monkeypatch.setattr(protocol, "load_mappings", lambda source, target: small)

    result = experiment("gfl", "yeast", "twitter", train_fold=0, seed=1, ratio=1, n_trees=1,
                        recursion=True, scorer_recursion=scorer_recursion, work_dir=tmp_path)

    def labels(directory):
        [facts] = (tmp_path / directory).rglob("*_facts.txt")
        return {x for x in facts.read_text().splitlines() if x.startswith("recursion_proteinclass(")}

    # It learns from the training fold's labels, never the test's.
    assert labels("scorer/train") == ({f"recursion_{p}" for p in result.train.pos} if scorer_recursion else set())
    # Its last test is the second mapping's source, with that source's own labels.
    source = protocol._translate(small[1], "proteinclass", 1, 1, False, prefix="13_")
    assert source.pos
    assert labels("scorer/test") == ({f"recursion_{p}" for p in source.pos} if scorer_recursion else set())
    # The final model has recursion either way.
    assert labels("model/train") >= {f"recursion_{p}" for p in result.train.pos}


@needs_java
def test_utilbrdn_learns_from_the_source_by_the_same_negatives_rule(tmp_path):
    mapping = load_mappings("nell_finances", "nell_sports")[0]

    experiment("utilbrdn", "nell_sports", "nell_finances", train_fold=0, seed=1, ratio=3, n_trees=1,
               mapping=mapping, work_dir=tmp_path)

    lines = {
        kind: [x for x in (tmp_path / "train" / f"train_{kind}.txt").read_text().splitlines() if "sourceDomain" in x]
        for kind in ("pos", "neg")
    }
    assert lines["pos"]
    assert len(lines["neg"]) == 3 * len(lines["pos"])
    assert not {x for x in lines["pos"]} & {x for x in lines["neg"]}


@needs_java
def test_gfl_measures_its_confidence_on_the_training_fold_and_keeps_a_quarter(tmp_path):
    result = experiment("gfl", "uwcse", "imdb", train_fold=0, seed=1, ratio=3, n_trees=1, work_dir=tmp_path)

    # The scorer's three tests use the same directory: the log keeps the last, so ask it again.
    trees = [p.read_text() for p in (tmp_path / "scorer").rglob("advisedbyTree0.tree")]
    scorer = RDNBoost(n_trees=1, log_prior=-1.8, seed=1).fit(result.train)
    assert scorer.trees == trees
    assert result.selection.confidence == scorer.evaluate(result.train).auc_pr
    pool = result.selection.pool_pos, result.selection.pool_neg
    assert sum(result.selection.kept) == sum(math.ceil(n / 4) for n in pool)
    # Its scorer gives almost every example the same score: every mapping gets a share.
    assert len(result.selection.kept) == len(load_mappings("imdb", "uwcse"))
    assert result.selection.kept_by_tie > 0 and min(result.selection.kept) > 0
    source = (tmp_path / "model" / "train" / "train_pos.txt").read_text()
    assert "sourceDomain" in source and "(20_" in source


@needs_java
def test_gfl_applies_its_weights_unless_told_not_to(tmp_path):
    weighted, plain = (
        experiment("gfl", "uwcse", "imdb", train_fold=0, seed=1, ratio=3, n_trees=1,
                   work_dir=tmp_path / name, **options)
        for name, options in (("weighted", {}), ("plain", {"unweighted": True}))
    )

    assert weighted.selection == plain.selection
    assert not (tmp_path / "plain" / "model" / "train" / "example_weights.txt").exists()
    lines = (tmp_path / "weighted" / "model" / "train" / "example_weights.txt").read_text().splitlines()
    assert len(lines) == sum(weighted.selection.kept)
    # Each mapping weighs a share of the training fold set by the confidence.
    total = sum(float(line.rsplit(" ", 1)[1]) for line in lines)
    mappings = sum(kept > 0 for kept in weighted.selection.kept)
    examples = len(weighted.train.pos) + len(weighted.train.neg)
    assert total == pytest.approx(mappings * (1 - weighted.selection.confidence / 2) * examples)


@needs_java
def test_gfl_without_selection_keeps_every_translated_example(tmp_path):
    result = experiment("gfl", "uwcse", "imdb", train_fold=0, seed=1, ratio=3, n_trees=1,
                        beta=1, unweighted=True, work_dir=tmp_path)

    selection = result.selection
    assert sum(selection.kept) == selection.pool_pos + selection.pool_neg
    assert min(selection.kept) > 0
    assert selection.confidence is None and not (tmp_path / "scorer").exists()
    assert not (tmp_path / "model" / "train" / "example_weights.txt").exists()


@needs_java
def test_the_same_seed_repeats_the_whole_experiment(tmp_path):
    runs = [
        experiment("treeboostler", "uwcse", "imdb", train_fold=0, seed=3, ratio=2, n_trees=1, work_dir=tmp_path / str(i))
        for i in range(2)
    ]

    assert runs[0].evaluation.probabilities == runs[1].evaluation.probabilities
    assert runs[0].trees == runs[1].trees


@pytest.mark.parametrize("arguments, message", [
    (dict(method="smart_tl", target="uwcse", source="imdb"), "unknown method"),
    (dict(method="rdnb", target="uwcse", source="imdb"), "no source"),
    (dict(method="treeboostler", target="uwcse", source=None), "needs a source"),
    (dict(method="treeboostler", target="uwcse", source="uwcse"), "must differ"),
    (dict(method="rdnb", target="uwcse", source=None, train_fold=9), "no fold 9"),
    (dict(method="treeboostler", target="uwcse", source="imdb", source_alpha=0.0), "utilbrdn"),
    (dict(method="utilbrdn", target="uwcse", source="imdb", unweighted=True), "only for gfl"),
    (dict(method="utilbrdn", target="uwcse", source="imdb", beta=1.0), "beta is only for gfl"),
    (dict(method="utilbrdn", target="yeast", source="twitter", recursion=True, scorer_recursion=True), "scorer_rec"),
    (dict(method="gfl", target="yeast", source="twitter", scorer_recursion=True), "with recursion"),
    (dict(method="gfl", target="uwcse", source="imdb", beta=0.0), "beta must be"),
    (dict(method="gfl", target="uwcse", source="imdb", beta=1.5), "beta must be"),
])
def test_rejects_what_it_cannot_run(arguments, message):
    with pytest.raises(ValueError, match=message):
        experiment(**{"train_fold": 0, "seed": 1, **arguments})
