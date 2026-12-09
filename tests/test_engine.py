import shutil

import pytest

from srltransfer import RDNBoost, load_fold, load_mappings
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
