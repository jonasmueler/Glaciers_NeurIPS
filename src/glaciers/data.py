"""PyTorch dataset that cuts patch sequences from one stack of scenes on the fly."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class GlacierSequences(Dataset):
    """Input and target patch sequences of one split.

    Args:
        stack: NDSI stack of shape (T, H, W).
        index: Index table with rows ``(t0, row, col)``.
        rows: Rows of the index table that belong to this split.
        size: Patch size in pixels.
        window: Number of input scenes, equal to the number of target scenes.
    """

    def __init__(
        self,
        stack: np.ndarray,
        index: np.ndarray,
        rows: np.ndarray,
        size: int = 50,
        window: int = 4,
    ) -> None:
        """Stores the stack and the rows of this split."""
        self.stack = np.asarray(stack, dtype=np.float32)
        self.entries = np.asarray(index)[np.asarray(rows)]
        self.size = size
        self.window = window

    def __len__(self) -> int:
        """Returns the number of sequences."""
        return len(self.entries)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns one sequence.

        Args:
            i: Position within this split.

        Returns:
            Input and target, each of shape (window, size, size), float32.
        """
        t0, r, c = (int(v) for v in self.entries[i])
        w, s = self.window, self.size
        patch = self.stack[t0 : t0 + 2 * w, r : r + s, c : c + s]
        return torch.from_numpy(patch[:w].copy()), torch.from_numpy(patch[w:].copy())


def save_stack(
    path: Path, stack: np.ndarray, dates: Sequence[np.datetime64], index: np.ndarray
) -> None:
    """Writes the stack, its period dates and the index table to one ``.npz`` file.

    Args:
        path: Output file.
        stack: NDSI stack of shape (T, H, W).
        dates: Period start date of each scene.
        index: Index table.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        stack=np.asarray(stack, dtype=np.float32),
        dates=np.array([str(np.datetime64(d, "D")) for d in dates]),
        index=np.asarray(index, dtype=np.int64),
    )


def load_stack(path: Path) -> tuple[np.ndarray, list[np.datetime64], np.ndarray]:
    """Reads a file written by :func:`save_stack`.

    Args:
        path: The ``.npz`` file.

    Returns:
        The stack, the dates and the index table.
    """
    with np.load(path) as f:
        dates = [np.datetime64(str(d), "D") for d in f["dates"]]
        return f["stack"], dates, f["index"]
