"""Evaluation of a model or baseline on a dataset."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data import DataLoader, Dataset


def resolve_device(name: str) -> torch.device:
    """Turns a device setting into a torch device.

    Args:
        name: ``auto`` (CUDA if available, else CPU) or a torch device string.

    Returns:
        The device.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(
    predict: Callable[[torch.Tensor], torch.Tensor],
    ds: Dataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Computes MSE and MAE over all samples of a dataset.

    Args:
        predict: Maps a batch of inputs to predictions of the targets' shape.
        ds: Dataset of (input, target) pairs.
        batch_size: Batch size.
        device: Device the inputs are moved to.

    Returns:
        ``mse`` and ``mae``, averaged over every predicted pixel of every sample.
    """
    squared, absolute, count = 0.0, 0.0, 0
    for x, y in DataLoader(ds, batch_size=batch_size, shuffle=False):
        x, y = x.to(device).float(), y.to(device).float()
        err = predict(x) - y
        squared += float((err**2).sum())
        absolute += float(err.abs().sum())
        count += err.numel()
    return {"mse": squared / count, "mae": absolute / count}
