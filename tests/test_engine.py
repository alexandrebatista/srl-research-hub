import shutil

import pytest

from srltransfer import RDNBoost, engine, load_fold, load_mappings
from srltransfer.engine import write_training_files

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")


def test_training_files_mark_domain_and_weight(tmp_path):
    target = load_fold("cora", 0)
    source = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")
    n_source = len(source.pos) + len(source.neg)

    write_training_files(tmp_path, target, source, [0.5] * n_source, RDNBoost())

    pos = (tmp_path / "train_pos.txt").read_text().splitlines()
    assert pos[0] == f"instance(targetDomain,1.0,{target.pos[0][:-1]})."
    assert f"instance(sourceDomain,0.5,{source.pos[0][:-1]})." in pos
    assert len(pos) == len(target.pos) + len(source.pos)
    facts = (tmp_path / "train_facts.txt").read_text().splitlines()
    assert len(facts) == len(target.facts) + len(source.facts)
    bk = (tmp_path / "train_bk.txt").read_text()
    assert "mode: samevenue(+venue,+venue)." in bk
    assert "setParam: maxTreeDepth=3." in bk


def test_source_weights_must_match_source_examples(tmp_path):
    target = load_fold("cora", 0)
    source = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")

    with pytest.raises(ValueError, match="weights"):
        write_training_files(tmp_path, target, source, [1.0], RDNBoost())


def test_negative_weight_is_rejected(tmp_path):
    target = load_fold("cora", 0)
    source = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")
    n = len(source.pos) + len(source.neg)

    with pytest.raises(ValueError, match="weights"):
        write_training_files(tmp_path, target, source, [-1.0] * n, RDNBoost())


def test_source_must_share_the_target_predicate(tmp_path):
    with pytest.raises(ValueError, match="target predicate"):
        write_training_files(
            tmp_path, load_fold("cora", 0), load_fold("imdb", 0), None, RDNBoost()
        )


@needs_java
def test_fit_and_evaluate_plain_rdnb(tmp_path):
    model = RDNBoost(n_trees=3, work_dir=tmp_path)

    model.fit(load_fold("uwcse", 0))
    result = model.evaluate(load_fold("uwcse", 1))

    test = load_fold("uwcse", 1)
    assert len(result.probabilities) == len(test.pos) + len(test.neg)
    assert all(0.0 <= p <= 1.0 for p in result.probabilities.values())
    assert 0.0 <= result.auc_pr <= 1.0
    assert 0.0 <= result.auc_roc <= 1.0
    assert result.cll <= 0.0
    assert len(model.trees) == 3
    assert test.pos[0] in result.probabilities
    assert test.neg[0] in result.probabilities


def _auc_roc(positives, negatives):
    """Chance that a positive scores above a negative, a tie counting half."""
    wins = sum((p > n) + (p == n) / 2 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


@needs_java
def test_positives_and_negatives_in_the_same_leaf_have_the_same_probability(tmp_path):
    # Most twitter examples end in the same leaves, so AUC-ROC depends on their ties.
    test = load_fold("twitter", 1)
    result = RDNBoost(n_trees=2, seed=1, work_dir=tmp_path).fit(load_fold("twitter", 0)).evaluate(test)

    scores = result.probabilities
    positives, negatives = [scores[e] for e in test.pos], [scores[e] for e in test.neg]
    assert set(positives) & set(negatives)
    assert _auc_roc(positives, negatives) == pytest.approx(result.auc_roc, abs=1e-3)


@needs_java
def test_fit_with_weighted_source(tmp_path):
    target = load_fold("cora", 0)
    source = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")
    weights = [0.5] * (len(source.pos) + len(source.neg))
    model = RDNBoost(n_trees=2, work_dir=tmp_path)

    model.fit(target, source=source, source_weights=weights)
    result = model.evaluate(load_fold("cora", 1))

    assert 0.0 <= result.auc_pr <= 1.0


def test_missing_metric_is_an_error():
    from srltransfer.engine import _metric

    with pytest.raises(RuntimeError, match="AUC PR"):
        _metric("% nothing here", "AUC PR")


def test_model_without_work_dir_creates_no_directory_until_fit():
    model = RDNBoost()

    assert model.work_dir is None


def _model_file(model, target):
    return (model.work_dir / "train" / "models" / "bRDNs" / f"{target}.model").read_text()


@needs_java
def test_seed_makes_runs_repeat(tmp_path):
    trees = []
    for run in range(2):
        model = RDNBoost(n_trees=2, seed=7, work_dir=tmp_path / str(run))
        model.fit(load_fold("uwcse", 0))
        trees.append(model.trees)

    assert trees[0] == trees[1]


@needs_java
def test_log_prior_is_the_models_starting_point(tmp_path):
    model = RDNBoost(n_trees=1, log_prior=-1.8, work_dir=tmp_path)

    model.fit(load_fold("uwcse", 0))

    assert _model_file(model, "advisedby").splitlines()[3] == "-1.8"


@needs_java
def test_default_log_prior_is_silva_2026s(tmp_path):
    model = RDNBoost(n_trees=1, work_dir=tmp_path)

    model.fit(load_fold("uwcse", 0))

    assert _model_file(model, "advisedby").splitlines()[3] == "-0.69"


@needs_java
def test_target_alpha_changes_the_model(tmp_path):
    probabilities = []
    for alpha in (1.0, 0.0):
        model = RDNBoost(n_trees=3, seed=7, target_alpha=alpha, work_dir=tmp_path / str(alpha))
        model.fit(load_fold("uwcse", 0))
        probabilities.append(model.evaluate(load_fold("uwcse", 1)).probabilities)

    assert probabilities[0] != probabilities[1]


@needs_java
def test_source_weights_change_the_model(tmp_path):
    target = load_fold("uwcse", 0)
    source = load_mappings("imdb", "uwcse")[4].translate_fold(load_fold("imdb", 0), "advisedby")
    n = len(source.pos) + len(source.neg)
    probabilities = []
    for weight in (1.0, 0.01):
        model = RDNBoost(n_trees=3, seed=7, work_dir=tmp_path / str(weight))
        model.fit(target, source=source, source_weights=[weight] * n)
        probabilities.append(model.evaluate(load_fold("uwcse", 1)).probabilities)

    assert probabilities[0] != probabilities[1]


@needs_java
def test_relative_work_dir_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = RDNBoost(n_trees=1, work_dir="runs/a")

    model.fit(load_fold("uwcse", 0))

    assert (tmp_path / "runs" / "a" / "train").is_dir()


@needs_java
def test_spaces_in_the_paths_do_not_change_the_results(tmp_path, monkeypatch):
    plain = RDNBoost(n_trees=1, seed=1, work_dir=tmp_path / "plain").fit(load_fold("uwcse", 0))
    expected = plain.evaluate(load_fold("uwcse", 1))
    installed = tmp_path / "my packages"
    installed.mkdir()
    shutil.copy(engine.JARS / "auc.jar", installed)
    monkeypatch.setattr(engine, "JARS", installed)

    model = RDNBoost(n_trees=1, seed=1, work_dir=tmp_path / "my runs" / "a b").fit(load_fold("uwcse", 0))

    assert model.evaluate(load_fold("uwcse", 1)) == expected


@needs_java
def test_an_auc_that_the_engine_cannot_compute_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "auc.jar").write_text("not a jar")
    monkeypatch.setattr(engine, "JARS", tmp_path)
    model = RDNBoost(n_trees=1, seed=1, work_dir=tmp_path / "run").fit(load_fold("uwcse", 0))

    with pytest.raises(RuntimeError, match="could not compute the AUC"):
        model.evaluate(load_fold("uwcse", 1))


@needs_java
def test_example_weights_change_the_model(tmp_path):
    target = load_fold("uwcse", 0)
    source = load_mappings("imdb", "uwcse")[4].translate_fold(load_fold("imdb", 0), "advisedby")
    light = {lit: 0.01 for lit in source.pos + source.neg}
    probabilities = []
    for name, weights in (("none", None), ("light", light)):
        model = RDNBoost(n_trees=3, seed=7, work_dir=tmp_path / name)
        model.fit(target, source=source, example_weights=weights)
        probabilities.append(model.evaluate(load_fold("uwcse", 1)).probabilities)

    assert probabilities[0] != probabilities[1]


def test_example_weights_must_name_training_examples(tmp_path):
    model = RDNBoost(n_trees=1, work_dir=tmp_path)

    with pytest.raises(ValueError, match="not a training example"):
        model.fit(load_fold("uwcse", 0), example_weights={"advisedby(nobody,none).": 0.5})


def test_example_weights_below_the_engine_minimum_are_rejected(tmp_path):
    target = load_fold("uwcse", 0)
    model = RDNBoost(n_trees=1, work_dir=tmp_path)

    with pytest.raises(ValueError, match="0.0001"):
        model.fit(target, example_weights={target.pos[0]: 0.00001})
