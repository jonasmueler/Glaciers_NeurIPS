"""Tests for the training loop, evaluation and seeding."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset, TensorDataset

from glaciers.config import TrainConfig
from glaciers.evaluate import evaluate
from glaciers.seed import set_seed
from glaciers.train import train

CFG = TrainConfig(
    learning_rate=1e-2,
    weight_decay=1e-3,
    batch_size=4,
    epochs=2,
    grad_clip=3.0,
    num_workers=0,
    device="cpu",
)


class TinyModel(nn.Module):
    """A small stand-in with the models' call signature."""

    def __init__(self) -> None:
        """Builds one linear layer over flattened 4 x 5 x 5 inputs."""
        super().__init__()
        self.linear = nn.Linear(100, 100)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor | None = None, teacher_forcing: bool = False
    ) -> torch.Tensor:
        """Maps (B, 4, 5, 5) to (B, 4, 5, 5)."""
        return self.linear(x.flatten(1)).reshape(x.shape)


class FakeRun:
    """Records what would be logged to W&B."""

    def __init__(self) -> None:
        """Starts with an empty record."""
        self.logged: list[dict[str, Any]] = []

    def log(self, data: dict[str, Any]) -> None:
        """Stores one log call."""
        self.logged.append(dict(data))


def _data(n: int, seed: int = 0) -> Dataset:
    """Random sequences of shape (4, 5, 5) with targets 2 * input."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 4, 5, 5, generator=g)
    return TensorDataset(x, 2 * x)


def test_train_runs_to_end(tmp_path: Path) -> None:
    """Training finishes all epochs and returns an existing checkpoint."""
    set_seed(0)
    path = train(TinyModel(), _data(10), _data(6, seed=1), CFG, None, tmp_path)
    assert path.exists()


def test_val_every_epoch(tmp_path: Path) -> None:
    """Train and validation loss are logged once per epoch."""
    run = FakeRun()
    set_seed(0)
    train(TinyModel(), _data(10), _data(6, seed=1), CFG, run, tmp_path)
    epochs = [d for d in run.logged if "val_loss" in d]
    assert [d["epoch"] for d in epochs] == [0, 1]
    assert all("train_loss" in d for d in epochs)


def test_evaluate_sample_weighted() -> None:
    """Metrics average over samples, not over batches of unequal size."""
    x = torch.zeros(5, 4, 5, 5)
    y = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1).expand(5, 4, 5, 5).clone()
    out = evaluate(lambda inp: torch.zeros_like(inp), TensorDataset(x, y), 2, torch.device("cpu"))
    assert abs(out["mse"] - (0 + 1 + 4 + 9 + 16) / 5) < 1e-6
    assert abs(out["mae"] - (0 + 1 + 2 + 3 + 4) / 5) < 1e-6


def test_seed_reproducible(tmp_path: Path) -> None:
    """Two runs with the same seed end with the same weights."""
    weights = []
    for k in range(2):
        set_seed(0)
        model = TinyModel()
        path = train(model, _data(10), _data(6, seed=1), CFG, None, tmp_path / str(k))
        weights.append(torch.load(path, weights_only=True))
    for key in weights[0]:
        torch.testing.assert_close(weights[0][key], weights[1][key])


class NaNModel(TinyModel):
    """Predicts NaN, as a diverged model would."""

    def forward(
        self, x: torch.Tensor, y: torch.Tensor | None = None, teacher_forcing: bool = False
    ) -> torch.Tensor:
        """Returns NaN in the input's shape, still connected to the weights."""
        return super().forward(x) * float("nan")


def test_checkpoint_written_even_if_val_is_nan(tmp_path: Path) -> None:
    """A diverged run still leaves a checkpoint behind, so the pipeline can report it."""
    set_seed(0)
    path = train(NaNModel(), _data(10), _data(6, seed=1), CFG, None, tmp_path)
    assert path.exists()
