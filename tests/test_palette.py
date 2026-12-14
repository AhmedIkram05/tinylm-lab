"""Palette tests: colours stay distinct at large sizes."""

from tinylm.palette import CATEGORICAL_20, categorical_colours


def test_categorical_20_has_twenty_distinct_colours() -> None:
    assert len(CATEGORICAL_20) == 20
    assert len(set(CATEGORICAL_20)) == 20
    assert len(set(categorical_colours(20))) == 20
    wrapped = categorical_colours(25)
    assert len(wrapped) == 25
    assert len(set(wrapped[:20])) == 20
    assert wrapped[20] == wrapped[0]
