import hashlib
from pathlib import Path

import pytest

from srltransfer import build_folds, list_folds, load_fold

RAW = Path(__file__).resolve().parents[1] / "datasets" / "raw"
FILE_NEGATIVES = ["cora", "imdb", "uwcse"]
SAMPLED_NEGATIVES = ["twitter", "yeast", "nell_finances", "nell_sports"]


def _args(literal):
    return tuple(literal.split("(", 1)[1].rstrip(").").split(","))


def test_raw_files_match_their_checksums():
    lines = (RAW / "SHA256SUMS").read_text().splitlines()
    sums = dict(reversed(line.split(maxsplit=1)) for line in lines)
    files = {str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.suffix in {".pl", ".db", ".csv"}}

    assert set(sums) == files and len(files) == 11
    for name, digest in sums.items():
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("dataset", FILE_NEGATIVES)
def test_raw_rebuilds_the_stored_folds_exactly(dataset):
    assert build_folds(dataset) == [load_fold(dataset, i) for i in list_folds(dataset)]


@pytest.mark.parametrize("dataset", SAMPLED_NEGATIVES)
def test_raw_rebuilds_all_but_the_sampled_negatives(dataset):
    built = build_folds(dataset)
    stored = [load_fold(dataset, i) for i in list_folds(dataset)]

    assert len(built) == len(stored)
    for b, s in zip(built, stored):
        assert b.facts == s.facts
        assert b.pos == s.pos
        assert b.modes == s.modes
        assert len(b.neg) == len(s.neg)


@pytest.mark.parametrize("dataset", SAMPLED_NEGATIVES)
def test_stored_and_rebuilt_negatives_follow_the_same_rule(dataset):
    """First argument: one of a positive's. Second: any constant of the positives."""
    stored = [load_fold(dataset, i) for i in list_folds(dataset)]
    built = build_folds(dataset)
    # NELL is sampled before it is split, so its rule holds over all folds together. Its
    # split drops up to two positives, whose constants may still appear in a negative.
    nell = dataset.startswith("nell")
    groups = [list(range(len(stored)))] if nell else [[i] for i in range(len(stored))]
    for group in groups:
        pos = {_args(p) for i in group for p in stored[i].pos}
        firsts = {a for a, _ in pos}
        constants = firsts | {b for _, b in pos}
        for folds in (stored, built):
            neg = [_args(n) for i in group for n in folds[i].neg]
            assert not pos & set(neg)
            outside = [n for n in neg if n[0] not in firsts or n[1] not in constants]
            assert len(outside) <= (0.02 * len(neg) if nell else 0)


def test_rebuilding_twice_gives_the_same_negatives():
    assert build_folds("yeast") == build_folds("yeast")


def test_unknown_dataset_is_a_clear_error():
    with pytest.raises(ValueError, match="imdb"):
        build_folds("webkb")


def test_raw_folder_is_not_listed_as_a_dataset():
    with pytest.raises(ValueError) as error:
        load_fold("webkb", 0)

    assert "imdb" in str(error.value) and "raw" not in str(error.value).split("known:")[1]


@pytest.mark.parametrize("dataset", ["yeast", "imdb", "nell_sports"])
def test_missing_raw_files_are_a_clear_error(dataset, tmp_path):
    (tmp_path / dataset).symlink_to(RAW.parent / dataset)

    with pytest.raises(ValueError, match="raw"):
        build_folds(dataset, root=tmp_path)
