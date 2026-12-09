from pathlib import Path

import pytest

from srltransfer import list_folds, load_fold, with_recursion

ROOT = Path(__file__).resolve().parents[1] / "datasets"


def test_load_fold_reads_every_file():
    fold = load_fold("imdb", 0)

    assert fold.dataset == "imdb"
    assert fold.target == "workedunder"
    assert fold.pos[0] == "workedunder(aeddiejemison,asoderberghsteven)."
    assert len(fold.pos) == 56
    assert len(fold.neg) == 112
    assert "actor(aeddiejemison)." in fold.facts
    assert "workedunder(+person,+person)." in fold.modes


def test_lines_are_counted_like_the_files():
    fold = load_fold("cora", 2)
    raw = (ROOT / "cora" / "fold02" / "facts.pl").read_text().splitlines()

    assert len(fold.facts) == len([line for line in raw if line.strip()])


def test_list_folds():
    assert list_folds("twitter") == [0, 1]
    assert list_folds("imdb") == [0, 1, 2, 3, 4]


def test_unknown_dataset_names_the_known_ones():
    with pytest.raises(ValueError, match="imdb"):
        load_fold("no_such_dataset", 0)


def test_missing_fold_is_an_error():
    with pytest.raises(ValueError, match="fold"):
        load_fold("twitter", 3)


def test_with_recursion_adds_modes_and_facts():
    fold = load_fold("yeast", 0)

    out = with_recursion(fold)

    rec = [f for f in out.facts if f.startswith("recursion_proteinclass(")]
    assert rec == ["recursion_" + p for p in fold.pos]
    assert out.facts[: len(fold.facts)] == fold.facts
    assert "recursion_proteinclass(`protein,+class)." in out.modes
    assert "recursion_proteinclass(+protein,`class)." in out.modes
    assert out.pos == fold.pos and out.neg == fold.neg


def test_with_recursion_is_idempotent():
    fold = load_fold("yeast", 0)

    assert with_recursion(with_recursion(fold)) == with_recursion(fold)


def test_missing_root_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="datasets folder"):
        load_fold("imdb", 0, root=tmp_path / "nowhere")


def test_empty_positives_is_a_clear_error(tmp_path):
    fold = tmp_path / "toy" / "fold00"
    fold.mkdir(parents=True)
    for name in ("pos", "neg", "facts", "modes"):
        (fold / f"{name}.pl").write_text("")

    with pytest.raises(ValueError, match="no positive"):
        load_fold("toy", 0, root=tmp_path)
