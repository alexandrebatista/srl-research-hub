import math
import shutil

import pytest

from srltransfer import bottom_clause, kl_divergence, semi_prop_features, smart_tl, target_distribution

needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")

MODES = [
    "workedunder(+person,+person).",
    "actor(+person).",
    "director(+person).",
    "movie(-movie,+person).",
    "genre(+person,-genre).",
    "female(+person).",
]
FACTS = [
    "actor(ann).", "director(bob).",
    "movie(m1,ann).", "movie(m2,ann).", "movie(m1,bob).",
    "genre(bob,drama).",
]


def test_bottom_clause_takes_one_layer_of_facts_about_the_head_constants():
    body = bottom_clause("workedunder(ann,bob)", MODES, FACTS)

    # recall 1: only the first movie of ann; m1 is shared, so it keeps one variable.
    assert body == sorted(["actor(A)", "director(B)", "movie(C,A)", "movie(C,B)", "genre(B,D)"])


def test_bottom_clause_does_not_chain_from_new_terms():
    modes = MODES + ["released(+movie,-year)."]
    body = bottom_clause("workedunder(ann,bob)", modes, FACTS + ["released(m1,y2000)."])

    assert not any(literal.startswith("released") for literal in body)


def test_bottom_clause_ignores_the_target_predicate_in_the_facts():
    body = bottom_clause("workedunder(ann,bob)", MODES, FACTS + ["workedunder(ann,bob)."])

    assert not any(literal.startswith("workedunder") for literal in body)


def test_bottom_clause_matches_constants_by_type():
    modes = ["sameperson(+person,+person).", "owns(+person,-thing).", "made(-thing,+thing)."]
    body = bottom_clause("sameperson(ann,bob)", modes, ["owns(ann,bob).", "made(x,bob)."])

    # bob is a person in the head and a thing in owns: two different terms.
    assert body == ["owns(A,C)"]


def test_bottom_clause_keeps_the_head_letters_when_a_head_constant_repeats():
    # workedunder(ann,ann) has one head term, but B stays reserved for the head, so that
    # semi_prop_features, which takes the first `arity` letters as the head's, sees C as new.
    body = bottom_clause("workedunder(ann,ann)", MODES, FACTS)

    assert body == ["actor(A)", "movie(C,A)"]
    assert semi_prop_features(body, 2) == ["actor(A)", "movie(C,A)"]


def test_bottom_clause_of_an_example_with_no_facts_is_empty():
    assert bottom_clause("workedunder(zed,yan)", MODES, FACTS) == []


def test_semi_prop_groups_literals_linked_by_new_variables():
    features = semi_prop_features(["actor(A)", "director(B)", "movie(C,A)", "movie(C,B)", "genre(B,D)"], 2)

    # As in the original: one pass gathers the literals on head variables only (and
    # anything linked to the first one); each later pass starts a group at the first
    # literal left and gathers what shares its new variables.
    assert features == ["actor(A),director(B)", "movie(C,A),movie(C,B)", "genre(B,D)"]


def test_semi_prop_follows_the_original_order_of_passes():
    # movie(C,A) comes before the head-only literal, so it starts the first group and
    # actor(A) joins it.
    features = semi_prop_features(["movie(C,A)", "actor(A)", "genre(B,D)"], 2)

    assert features == ["movie(C,A),actor(A)", "genre(B,D)"]


def test_semi_prop_joins_a_literal_that_shares_any_new_variable():
    # cast(C,D) shares C with the group and brings D, which is new to it.
    assert semi_prop_features(["movie(C,A)", "cast(C,D)"], 2) == ["movie(C,A),cast(C,D)"]


def test_semi_prop_of_an_empty_clause_is_empty():
    assert semi_prop_features([], 2) == []


def test_kl_divergence_of_identical_samples_is_zero():
    assert kl_divergence([0.1, 0.4, 0.9], [0.1, 0.4, 0.9]) == 0


def test_kl_divergence_uses_shared_bins_on_zero_to_one():
    # Two bins on [0, 1]; densities (count / (n * width)): ps = [2, 0], pt = [1, 1].
    expected = 2 * math.log(2 / 1) + 1e-10 * math.log(1e-10 / (1 + 1e-10))
    assert kl_divergence([0.1, 0.2], [0.1, 0.9]) == pytest.approx(expected)


def test_kl_divergence_takes_as_many_bins_as_the_smaller_sample():
    # One bin: everything falls in it, whatever the values.
    assert kl_divergence([0.1], [0.2, 0.9, 0.95]) == 0


def test_kl_divergence_puts_one_in_the_last_bin():
    assert kl_divergence([1.0, 0.9], [0.8, 0.6]) == 0


def test_kl_divergence_rejects_values_outside_zero_to_one():
    with pytest.raises(ValueError, match="out of"):
        kl_divergence([1.5], [0.5])


def test_kl_divergence_needs_samples():
    with pytest.raises(ValueError, match="empty"):
        kl_divergence([], [0.5])


def test_target_distribution_gives_one_probability_per_test_example():
    probabilities = target_distribution("imdb", train_fold=0, test_fold=1, propositionalization="bcp")

    from srltransfer import load_fold
    test = load_fold("imdb", 1)
    assert len(probabilities) == len(test.pos) + len(test.neg)
    assert all(0 <= p <= 1 for p in probabilities)
    # The positives score higher on average: the features carry some signal.
    n = len(test.pos)
    assert sum(probabilities[:n]) / n > sum(probabilities[n:]) / (len(probabilities) - n)


def test_bernoulli_naive_bayes_uses_the_prior_and_the_absent_features():
    from srltransfer.smarttl import _bernoulli_naive_bayes

    probabilities = _bernoulli_naive_bayes([{"a"}, {"a"}, set()], [1, 1, 0], [{"a"}], ["a", "b"])

    # scikit-learn's BernoulliNB with alpha = 0.08: P(f | y) = (count + alpha) / (n_y + 2 alpha),
    # absent features count with 1 - P(f | y), and the prior is the class frequency.
    a = 0.08
    p1a, p1b, p0a, p0b = (2 + a) / (2 + 2 * a), a / (2 + 2 * a), a / (1 + 2 * a), a / (1 + 2 * a)
    joint1 = math.log(2 / 3) + math.log(p1a) + math.log(1 - p1b)
    joint0 = math.log(1 / 3) + math.log(p0a) + math.log(1 - p0b)
    assert probabilities == [pytest.approx(1 / (1 + math.exp(joint0 - joint1)))]


def test_the_two_propositionalizations_give_different_distributions():
    bcp = target_distribution("imdb", train_fold=0, test_fold=1, propositionalization="bcp")
    semi = target_distribution("imdb", train_fold=0, test_fold=1, propositionalization="semi_prop")

    assert bcp != semi


def test_unknown_propositionalization_is_rejected():
    with pytest.raises(ValueError, match="propositionalization"):
        target_distribution("imdb", train_fold=0, test_fold=1, propositionalization="cilp")


def test_train_and_test_folds_must_differ():
    with pytest.raises(ValueError, match="differ"):
        target_distribution("imdb", train_fold=0, test_fold=0)


@needs_java
def test_source_distribution_is_rdn_b_with_the_thesis_prior_on_the_test_fold(tmp_path):
    from srltransfer import RDNBoost, load_fold
    from srltransfer.smarttl import source_distribution

    probabilities = source_distribution("imdb", train_fold=0, test_fold=1, n_trees=1, seed=1,
                                        work_dir=tmp_path / "hub")

    test = load_fold("imdb", 1)
    model = RDNBoost(n_trees=1, log_prior=-1.8, seed=1, work_dir=tmp_path / "direct")
    expected = model.fit(load_fold("imdb", 0)).evaluate(test).probabilities
    assert probabilities == [expected[e] for e in [*test.pos, *test.neg]]


@needs_java
def test_ranks_sources_by_divergence(tmp_path):
    ranking = smart_tl("uwcse", ["imdb", "twitter"], n_trees=2, seed=1, work_dir=tmp_path)

    assert [source for source, _ in ranking] in (["imdb", "twitter"], ["twitter", "imdb"])
    assert ranking[0][1] <= ranking[1][1]
    assert (tmp_path / "imdb").is_dir()


def test_the_target_is_not_its_own_source():
    with pytest.raises(ValueError, match="target"):
        smart_tl("imdb", ["imdb", "uwcse"])
