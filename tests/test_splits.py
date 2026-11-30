"""Tests for the temporal split and the paper's random split."""

import numpy as np

from glaciers.sequences import sequence_index
from glaciers.splits import paper_split, temporal_split

N_SCENES, SIZE, WINDOW = 36, 50, 4
INDEX = sequence_index(N_SCENES, (800, 800), size=SIZE, stride=10, window=WINDOW)


def _temporal() -> "object":
    """Temporal split with the defaults of configs/parvati.yaml."""
    return temporal_split(
        INDEX, n_scenes=N_SCENES, n_test_scenes=12, window=WINDOW, size=SIZE, val_col_start=650
    )


def test_temporal_split_no_shared_scene() -> None:
    """No scene is used by both a training and a test sequence."""
    split = _temporal()
    train_last = (INDEX[split.train, 0] + 2 * WINDOW).max()
    test_first = INDEX[split.test, 0].min()
    assert train_last <= 24
    assert test_first >= 24


def test_temporal_split_no_shared_pixel() -> None:
    """Training and validation patches are one patch width apart."""
    split = _temporal()
    assert (INDEX[split.val, 2] >= 650).all()
    assert (INDEX[split.train, 2] + SIZE <= 600).all()
    assert len(split.train) > 0 and len(split.val) > 0


def test_temporal_split_enough_test_sequences() -> None:
    """Every patch location has at least two test sequences."""
    split = _temporal()
    locations, counts = np.unique(INDEX[split.test, 1:], axis=0, return_counts=True)
    assert len(locations) == 76 * 76
    assert counts.min() >= 2


def test_paper_split_deterministic() -> None:
    """The same seed gives the same split, with 72/8/20 % of the sequences."""
    a = paper_split(INDEX, seed=0)
    b = paper_split(INDEX, seed=0)
    np.testing.assert_array_equal(a.train, b.train)
    n = len(INDEX)
    assert abs(len(a.test) - 0.2 * n) <= 1
    assert abs(len(a.val) - 0.08 * n) <= 1
    assert len(a.train) + len(a.val) + len(a.test) == n
    assert len(np.intersect1d(a.train, a.test)) == 0
