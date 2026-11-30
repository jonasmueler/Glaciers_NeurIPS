"""Training loop with per-epoch validation and the best checkpoint."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from glaciers.config import TrainConfig
from glaciers.evaluate import evaluate, resolve_device

logger = logging.getLogger(__name__)


class Run(Protocol):
    """The part of a W&B run the loop uses."""

    def log(self, data: dict[str, Any]) -> None:
        """Logs one set of values."""


def train(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    cfg: TrainConfig,
    run: Run | None,
    out_dir: Path,
) -> Path:
    """Trains a model with AdamW and MSE, using teacher forcing.

    After every epoch the whole validation set is evaluated; the weights with
    the lowest validation MSE are kept; the first epoch is always saved, so a
    diverged run still leaves a checkpoint.

    Args:
        model: Model with ``forward(x, y, teacher_forcing)``.
        train_ds: Training sequences.
        val_ds: Validation sequences.
        cfg: Training settings.
        run: W&B run (or anything with ``log``); None to log nothing.
        out_dir: Folder for ``best.pt``.

    Returns:
        Path of the best checkpoint (the model's state dict).
    """
    device = resolve_device(cfg.device)
    model = model.to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = nn.MSELoss()
    loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    best = float("inf")
    for epoch in range(cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device).float(), y.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(x, y, teacher_forcing=True), y)
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total += float(loss.detach()) * x.size(0)
            n += x.size(0)
        model.eval()
        val = evaluate(lambda inp: model(inp), val_ds, cfg.batch_size, device)
        record = {"epoch": epoch, "train_loss": total / n, "val_loss": val["mse"]}
        logger.info("epoch %d: train %.6f, val %.6f", epoch, record["train_loss"], val["mse"])
        if run is not None:
            run.log(record)
        if val["mse"] < best or not best_path.exists():
            best = val["mse"]
            torch.save(model.state_dict(), best_path)
    return best_path
