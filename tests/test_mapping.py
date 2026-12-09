import pytest

from srltransfer import load_fold, load_mappings


def test_load_mappings_for_a_pair():
    mappings = load_mappings("imdb", "cora")

    assert [m.id for m in mappings] == [0, 1, 2, 3, 4]
    first = mappings[0]
    assert first.source == "imdb" and first.target == "cora"
    assert first.relations["workedunder"] == "samevenue"
    assert first.relations["actor"] is None
    assert first.types["person"] == "venue"


def test_unknown_pair_is_an_error():
    with pytest.raises(ValueError, match="cora"):
        load_mappings("cora", "twitter")


def test_source_relation_for_the_target():
    mappings = load_mappings("imdb", "cora")

    assert mappings[0].source_relation_for("samevenue") == "workedunder"
    assert mappings[1].source_relation_for("samevenue") == "genre"


def test_translate_with_the_source_target_keeps_its_positives():
    source = load_fold("imdb", 0)
    out = load_mappings("imdb", "cora")[0].translate_fold(source, "samevenue")

    assert out.target == "samevenue"
    assert out.pos == [
        "samevenue(" + ",".join("source" + a for a in p[12:-2].split(",")) + ")."
        for p in source.pos
    ]
    assert len(out.neg) == 2 * len(out.pos)
    names = {lit.split("(")[0] for lit in out.facts}
    assert names == {"haswordvenue"}
    assert all("(source" in lit for lit in out.facts + out.neg)


def test_translate_retargets_to_the_mapped_relation():
    source = load_fold("imdb", 0)
    out = load_mappings("imdb", "cora")[1].translate_fold(source, "samevenue")

    genre = [f for f in source.facts if f.startswith("genre(")]
    assert len(out.pos) == len(genre)
    assert out.pos[0] == "samevenue(" + ",".join(
        "source" + a for a in genre[0][6:-2].split(",")
    ) + ")."
    # workedunder maps to nothing here, so the old positives do not survive as facts.
    assert all(lit.split("(")[0] in {"samevenue", "venue"} for lit in out.facts)


def test_negatives_are_typed_new_and_reproducible():
    source = load_fold("imdb", 0)
    mapping = load_mappings("imdb", "cora")[1]

    a = mapping.translate_fold(source, "samevenue", seed=7)
    b = mapping.translate_fold(source, "samevenue", seed=7)
    c = mapping.translate_fold(source, "samevenue", seed=8)

    assert a.neg == b.neg and a.neg != c.neg
    assert not set(a.neg) & set(a.pos)
    assert len(set(a.neg)) == len(a.neg)
    # genre(+person,+genre): negatives pair a person constant with a genre constant.
    genres = {f[:-2].split(",")[1] for f in source.facts if f.startswith("genre(")}
    for lit in a.neg:
        first, second = lit[len("samevenue("):-2].split(",")
        assert second[len("source"):] in genres
        assert first[len("source"):] not in genres


def test_modes_use_target_types():
    out = load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "samevenue")

    assert "samevenue(+venue,+venue)." in out.modes
    assert "haswordvenue(+venue,+word)." in out.modes


def test_recursion_adds_modes_and_facts():
    source = load_fold("twitter", 0)
    mapping = load_mappings("twitter", "yeast")[0]
    relation = mapping.source_relation_for("proteinclass")

    out = mapping.translate_fold(source, "proteinclass", recursion=True)

    assert sum(1 for f in out.facts if f.startswith("recursion_proteinclass(")) == len(out.pos)
    assert any(m.startswith("recursion_proteinclass(`") for m in out.modes)
    assert relation == "accounttype"


def test_wrong_domain_is_rejected():
    mapping = load_mappings("imdb", "cora")[0]

    with pytest.raises(ValueError, match="imdb"):
        mapping.translate_fold(load_fold("uwcse", 0), "samevenue")


def test_unmapped_target_is_rejected():
    with pytest.raises(ValueError, match="advisedby"):
        load_mappings("imdb", "cora")[0].translate_fold(load_fold("imdb", 0), "advisedby")
