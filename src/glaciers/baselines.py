"""Baselines without learned parameters."""

from __future__ import annotations

import torch


def persistence(x: torch.Tensor, horizon: int = 4) -> torch.Tensor:
    """Predicts that the last input scene stays unchanged.

    Args:
        x: Input sequences of shape (B, T, H, W).
        horizon: Number of future scenes to predict.

    Returns:
        The last input scene repeated ``horizon`` times, shape (B, horizon, H, W).
    """
    return x[:, -1:].repeat(1, horizon, 1, 1)
