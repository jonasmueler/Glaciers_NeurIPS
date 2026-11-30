"""Tests for the sequence dataset and the stack file."""

from pathlib import Path

import numpy as np

from glaciers.data import GlacierSequences, load_stack, save_stack
from glaciers.sequences import sequence_index


def _stack() -> np.ndarray:
    """A stack of 12 scenes of 80 x 90 px where scene t has value t."""
    return np.broadcast_to(np.arange(12, dtype=np.float32)[:, None, None], (12, 80, 90)).copy()


def test_item_content() -> None:
    """Input and target are the consecutive scenes after t0."""
    stack = _stack()
    index = np.array([[3, 0, 0]])
    x, y = GlacierSequences(stack, index, rows=np.array([0]))[0]
    assert x.shape == (4, 50, 50) and y.shape == (4, 50, 50)
    assert x[:, 0, 0].tolist() == [3.0, 4.0, 5.0, 6.0]
    assert y[:, 0, 0].tolist() == [7.0, 8.0, 9.0, 10.0]


def test_item_location() -> None:
    """The patch is cut at the row and column of the index row."""
    stack = np.random.default_rng(0).random((12, 80, 90)).astype(np.float32)
    index = np.array([[0, 10, 20]])
    x, y = GlacierSequences(stack, index, rows=np.array([0]))[0]
    np.testing.assert_array_equal(x.numpy(), stack[0:4, 10:60, 20:70])
    np.testing.assert_array_equal(y.numpy(), stack[4:8, 10:60, 20:70])


def test_stack_roundtrip(tmp_path: Path) -> None:
    """Stack, dates and index table survive saving and loading."""
    stack = _stack()
    dates = [np.datetime64(f"2014-{m:02d}-01") for m in range(1, 13)]
    index = sequence_index(12, (80, 90), size=50, stride=10, window=4)
    save_stack(tmp_path / "s.npz", stack, dates, index)
    s2, d2, i2 = load_stack(tmp_path / "s.npz")
    np.testing.assert_array_equal(s2, stack)
    assert d2 == dates
    np.testing.assert_array_equal(i2, index)
