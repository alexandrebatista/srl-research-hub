import math
import shutil

import pytest

from srltransfer import Evaluation, Fold, RDNBoost, gfl_multi_mapping, gfl_weight, list_folds, load_fold, load_mappings, select_source

from srltransfer import gfl
from srltransfer.gfl import fit_with_selection

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")


def test_gfl_weight_follows_silva_2026():
    c, confidence, gamma = 0.5, 0.8, 1.0
    core = (1 - c**confidence) / confidence

    assert gfl_weight(c, confidence, gamma) == pytest.approx(confidence * (1 - c) ** gamma * core + 0.2)


def test_gfl_weight_uses_the_log_loss_when_lambda_is_zero():
    assert gfl_weight(0.25, 0.0, 1.0) == pytest.approx(1.0)  # (1 - conf) * 1 with conf = 0
    assert gfl_weight(0.25, 0.00001, 1.0) == pytest.approx(
        0.00001 * 0.75 * -math.log(0.25) + (1 - 0.00001)
    )


def test_gfl_weight_has_a_floor_and_clips_the_score():
    assert gfl_weight(1.0, 1.0, 5.0) == 0.01
    assert gfl_weight(0.0, 1.0, 1.0) == pytest.approx((1 - 1e-6) * (1 - 1e-6) / 1.0)


def _scores(prefix, positives, negatives):
    """One mapping's scores: literal -> (is positive, probability of its label)."""
    out = {f"p({prefix}{i})." : (True, c) for i, c in enumerate(positives)}
    out.update({f"p({prefix}n{i})." : (False, c) for i, c in enumerate(negatives)})
    return out


def test_keeps_the_top_beta_of_each_class_over_all_mappings():
    scores = [_scores("a", [0.9, 0.1], [0.9, 0.8]), _scores("b", [0.2, 0.95], [0.1, 0.7])]

    chosen = select_source(scores, confidence=0.8, gamma=1.0, beta=0.25, target_counts=(10, 20))

    # ceil(0.25 * 4) = 1 per class: the lowest probability has the highest weight.
    assert set(chosen) == {"p(a1).", "p(bn0)."}
    assert chosen["p(a1)."][0] == 0 and chosen["p(bn0)."][0] == 1


def test_a_single_mapping_keeps_every_example():
    scores = [_scores("a", [0.9, 0.1, 0.5], [0.3])]

    chosen = select_source(scores, confidence=0.8, gamma=1.0, beta=0.25, target_counts=(10, 20))

    assert len(chosen) == 4


def test_weights_are_scaled_to_a_share_of_the_target_per_mapping_and_class():
    scores = [_scores("a", [0.9, 0.1, 0.5], [0.3, 0.6]), _scores("b", [0.4], [0.2])]
    confidence = 0.6

    chosen = select_source(scores, confidence=confidence, gamma=1.0, beta=1.0, target_counts=(10, 20))

    share = 1 - 0.5 * confidence
    pos_a = sum(w for lit, (m, w) in chosen.items() if m == 0 and "n" not in lit)
    neg_b = sum(w for lit, (m, w) in chosen.items() if m == 1 and "n" in lit)
    assert pos_a == pytest.approx(10 * share)
    assert neg_b == pytest.approx(20 * share)


def test_ties_keep_the_order_the_examples_came_in():
    scores = [_scores("a", [0.5, 0.5, 0.5, 0.5], [0.5]), _scores("b", [0.5], [0.5])]

    chosen = select_source(scores, confidence=0.8, gamma=1.0, beta=0.25, target_counts=(10, 20))

    assert [lit for lit in chosen if "n" not in lit] == ["p(a0).", "p(a1)."]


def test_mappings_must_go_to_the_target():
    with pytest.raises(ValueError, match="goes to"):
        gfl_multi_mapping("uwcse", load_mappings("imdb", "cora")[:1])


@needs_java
def test_trains_on_each_fold_with_another_fold_for_validation(tmp_path):
    mappings = load_mappings("imdb", "uwcse")[:2]

    results = gfl_multi_mapping("uwcse", mappings, n_trees=2, seed=1, work_dir=tmp_path)

    folds = list_folds("uwcse")
    assert [r.train_fold for r in results] == folds
    for r in results:
        assert r.validation_fold in folds and r.validation_fold != r.train_fold
        assert 0.0 <= r.scorer_auc_pr <= 1.0
        assert 0 < r.selected <= math.ceil(0.25 * r.pool_pos) + math.ceil(0.25 * r.pool_neg)
        tested = [load_fold("uwcse", i) for i in folds if i not in (r.train_fold, r.validation_fold)]
        assert len(r.evaluation.probabilities) == sum(len(f.pos) + len(f.neg) for f in tested)


@needs_java
def test_same_seed_repeats_exactly(tmp_path):
    mappings = load_mappings("imdb", "uwcse")[:2]
    runs = [
        gfl_multi_mapping("uwcse", mappings, n_trees=2, seed=3, work_dir=tmp_path / str(i))
        for i in range(2)
    ]

    assert [r.evaluation.probabilities for r in runs[0]] == [r.evaluation.probabilities for r in runs[1]]


@needs_java
def test_weighted_changes_the_model(tmp_path):
    mappings = load_mappings("imdb", "uwcse")[:2]
    runs = [
        gfl_multi_mapping("uwcse", mappings, weighted=w, n_trees=2, seed=3, work_dir=tmp_path / str(w))
        for w in (False, True)
    ]

    assert [r.selected for r in runs[0]] == [r.selected for r in runs[1]]
    assert [r.evaluation.probabilities for r in runs[0]] != [r.evaluation.probabilities for r in runs[1]]


@needs_java
def test_beta_one_unweighted_is_the_default_baseline(tmp_path):
    mappings = load_mappings("imdb", "uwcse")[:2]

    results = gfl_multi_mapping("uwcse", mappings, beta=1.0, n_trees=1, seed=1, work_dir=tmp_path)

    for r in results:
        assert r.scorer_auc_pr is None
        assert r.selected == r.pool_pos + r.pool_neg


@needs_java
def test_each_mapping_gets_its_own_constants(tmp_path):
    # Shared constants would let one mapping's facts predict another mapping's examples.
    mappings = load_mappings("imdb", "uwcse")[:2]

    gfl_multi_mapping("uwcse", mappings, beta=1.0, n_trees=1, seed=1, work_dir=tmp_path)

    pos = (tmp_path / "fold00" / "model" / "train" / "train_pos.txt").read_text()
    for m in mappings:
        assert f"({m.id}_" in pos
    assert "advisedby(source" not in pos


@needs_java
def test_the_original_setup_breaks_ties_by_the_order_of_the_mappings(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(gfl, "select_source", lambda *args, **kwargs: seen.append(kwargs) or select_source(*args, **kwargs))

    gfl_multi_mapping("uwcse", load_mappings("imdb", "uwcse")[:2], n_trees=1, seed=1, work_dir=tmp_path)

    assert seen and all(call["tie_seed"] is None for call in seen)


@pytest.mark.parametrize("gamma", [0.2, 0.5, 1.0, 5.0])
@pytest.mark.parametrize("confidence", [0.1, 0.9])
def test_neither_the_confidence_nor_gamma_changes_what_is_kept(gamma, confidence):
    # The weight only falls as c grows, so the ranking is the ranking of c, unless the
    # confidence is so close to 1 that weights reach the floor.
    scores = [_scores("a", [0.95, 0.4, 0.7, 0.2], [0.1, 0.8]), _scores("b", [0.3, 0.6, 0.9, 0.5], [0.5, 0.9])]

    chosen = select_source(scores, confidence=confidence, gamma=gamma, beta=0.25, target_counts=(10, 20))

    assert set(chosen) == {"p(a3).", "p(b0).", "p(an0)."}


def test_counts_what_the_tie_rule_chose_instead_of_the_score(monkeypatch):
    fold = load_fold("uwcse", 0)

    def mapping(name):
        literals = [f"advisedby({name}{i},x)." for i in range(8)]
        return Fold("imdb", "advisedby", literals[:4], literals[4:], [], fold.modes)

    a, b = mapping("a"), mapping("b")
    # One positive of b is the worst predicted (kept by its score); all else ties.
    p_true = {b.pos[3]: 0.1}
    monkeypatch.setattr(RDNBoost, "fit", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(RDNBoost, "evaluate", lambda self, test: Evaluation(
        0.7, 0.5, -1.0, 0.5, 0.5, 0.5, 0.5, {lit: p_true.get(lit, 0.5) for lit in test.pos + test.neg}
    ))

    _, selection = fit_with_selection(
        fold, [a, b], fold, beta=0.25, gamma=0.5, weighted=False, recursion=False, n_trees=1,
        log_prior=-1.8, seed=1, work_dir=None,
    )

    assert selection.confidence == 0.7
    assert (selection.pool_pos, selection.pool_neg) == (8, 8)
    assert selection.kept == [3, 1]
    assert selection.kept_by_tie == 3


def test_a_tie_seed_draws_only_among_ties():
    # Per class: one clear winner, then 20 ties for the 4 places left.
    scores = [_scores("a", [0.1] + [0.5] * 9, [0.9] * 10), _scores("b", [0.5] * 10, [0.2] + [0.9] * 9)]

    def kept(tie_seed):
        return set(select_source(scores, confidence=0.8, gamma=0.5, beta=0.25, target_counts=(10, 20), tie_seed=tie_seed))

    draws = [kept(seed) for seed in range(20)]
    assert all({"p(a0).", "p(bn0)."} <= draw and len(draw) == 10 for draw in draws)
    assert kept(3) == draws[3]
    assert len({frozenset(draw) for draw in draws}) > 10
    positives = [lit for draw in draws for lit in draw - {"p(a0)."} if "n" not in lit]
    assert 20 < sum("(b" in lit for lit in positives) < 60  # 80 places, half of the pool in each mapping
