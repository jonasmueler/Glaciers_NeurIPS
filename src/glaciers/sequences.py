"""Patches and sequences of patches cut from a stack of scenes.

Sequences are not stored as copies. A row ``(t0, row, col)`` of the index
table names the patch at ``(row, col)`` in the scenes ``t0 .. t0 + 2 * window - 1``:
the first ``window`` scenes are the input, the next ``window`` the target.
"""

from __future__ import annotations

import numpy as np


def _starts(length: int, size: int, stride: int) -> np.ndarray:
    """Lists the start positions of patches along one axis.

    Args:
        length: Axis length in pixels.
        size: Patch size in pixels.
        stride: Step between patches in pixels.

    Returns:
        Start positions ``0, stride, ...`` of all patches that fit.
    """
    return np.arange(0, length - size + 1, stride)


def extract_patches(img: np.ndarray, size: int, stride: int) -> np.ndarray:
    """Cuts an image into square patches, row by row.

    Args:
        img: Image of shape (H, W).
        size: Patch size in pixels.
        stride: Step between patches in pixels.

    Returns:
        Patches of shape (N, size, size); within a row of patches the column
        index runs first.
    """
    return np.stack(
        [
            img[r : r + size, c : c + size]
            for r in _starts(img.shape[0], size, stride)
            for c in _starts(img.shape[1], size, stride)
        ]
    )


def reassemble(patches: np.ndarray, shape: tuple[int, int], size: int, stride: int) -> np.ndarray:
    """Puts patches back into an image, averaging where they overlap.

    Args:
        patches: Patches in the order of :func:`extract_patches`.
        shape: Image shape (H, W).
        size: Patch size in pixels.
        stride: Step between patches in pixels.

    Returns:
        Image of shape ``shape``; pixels no patch covers are NaN.
    """
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.float64)
    positions = [
        (r, c) for r in _starts(shape[0], size, stride) for c in _starts(shape[1], size, stride)
    ]
    for (r, c), patch in zip(positions, patches, strict=True):
        total[r : r + size, c : c + size] += patch
        count[r : r + size, c : c + size] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total / count).astype(patches.dtype)


def sequence_index(
    n_scenes: int, shape: tuple[int, int], size: int, stride: int, window: int
) -> np.ndarray:
    """Builds the index table of all patch sequences.

    Args:
        n_scenes: Number of scenes in the stack.
        shape: Scene shape (H, W).
        size: Patch size in pixels.
        stride: Step between patches in pixels.
        window: Number of input scenes, equal to the number of target scenes.

    Returns:
        Integer array of shape (N, 3) with rows ``(t0, row, col)`` for every
        ``t0`` with ``t0 + 2 * window <= n_scenes`` and every patch position.
    """
    t0s = np.arange(0, n_scenes - 2 * window + 1)
    rows = _starts(shape[0], size, stride)
    cols = _starts(shape[1], size, stride)
    t, r, c = np.meshgrid(t0s, rows, cols, indexing="ij")
    return np.stack([t.ravel(), r.ravel(), c.ravel()], axis=1).astype(np.int64)
