"""Train, validation and test splits over the sequence index table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    """Row numbers of the index table that belong to each split.

    Attributes:
        train: Rows used for training.
        val: Rows used for validation.
        test: Rows used for testing.
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def temporal_split(
    index: np.ndarray,
    n_scenes: int,
    n_test_scenes: int,
    window: int,
    size: int,
    val_col_start: int,
) -> SplitIndices:
    """Splits by time for testing and by space for validation.

    Test sequences use only the last ``n_test_scenes`` scenes; training and
    validation sequences use only the scenes before them, so no scene is
    shared. Within the training period, validation patches start at column
    ``val_col_start`` or later, and training patches end at least one patch
    width before it, so no pixel is shared either.

    Args:
        index: Index table from :func:`glaciers.sequences.sequence_index`.
        n_scenes: Number of scenes in the stack.
        n_test_scenes: Number of last scenes reserved for testing.
        window: Number of input scenes, equal to the number of target scenes.
        size: Patch size in pixels.
        val_col_start: First pixel column of the validation block.

    Returns:
        The split.
    """
    t0, col = index[:, 0], index[:, 2]
    boundary = n_scenes - n_test_scenes
    test = np.flatnonzero(t0 >= boundary)
    early = t0 + 2 * window <= boundary
    val = np.flatnonzero(early & (col >= val_col_start))
    train = np.flatnonzero(early & (col + size <= val_col_start - size))
    return SplitIndices(train=train, val=val, test=test)


def paper_split(
    index: np.ndarray, seed: int, test_frac: float = 0.2, val_frac: float = 0.1
) -> SplitIndices:
    """Splits sequences at random.

    This split shares scenes and pixels between training and testing.

    Args:
        index: Index table.
        seed: Random seed.
        test_frac: Share of all sequences used for testing.
        val_frac: Share of the remaining sequences used for validation.

    Returns:
        The split.
    """
    rows = np.random.default_rng(seed).permutation(len(index))
    n_test = round(len(rows) * test_frac)
    rest = rows[n_test:]
    n_val = round(len(rest) * val_frac)
    return SplitIndices(
        train=np.sort(rest[n_val:]), val=np.sort(rest[:n_val]), test=np.sort(rows[:n_test])
    )


def split_summary(split: SplitIndices, index: np.ndarray, window: int) -> dict[str, int]:
    """Counts sequences and the scene range of each split.

    Args:
        split: The split.
        index: Index table.
        window: Number of input scenes, equal to the number of target scenes.

    Returns:
        Number of sequences per split and the first and last scene each split touches.
    """
    out: dict[str, int] = {}
    for name in ("train", "val", "test"):
        rows = getattr(split, name)
        out[f"n_{name}"] = int(len(rows))
        if len(rows):
            out[f"{name}_first_scene"] = int(index[rows, 0].min())
            out[f"{name}_last_scene"] = int(index[rows, 0].max() + 2 * window - 1)
    return out
