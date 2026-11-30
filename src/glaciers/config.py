"""Run configuration, loaded from one YAML file.

Every setting of a run lives in the YAML file. Unknown keys are rejected so a
typo cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    """Where and what to download.

    Attributes:
        stac_url: STAC API endpoint of the Planetary Computer.
        collection: STAC collection name.
        platform: Satellite platform used as a filter.
        bbox: Bounding box (min lon, min lat, max lon, max lat).
        years: Years to download, inclusive.
        max_cloud: Maximum scene cloud cover in percent.
        max_missing: Maximum share of missing pixels per scene, in [0, 1].
        bands: Band common names to load.
        resolution: Pixel size in metres.
    """

    stac_url: str
    collection: str
    platform: str
    bbox: tuple[float, float, float, float]
    years: list[int]
    max_cloud: float
    max_missing: float
    bands: list[str]
    resolution: int


@dataclass(frozen=True)
class PreprocessConfig:
    """Preprocessing settings.

    Attributes:
        roi: Pixel region (row start, row end, column start, column end).
        period_months: Length of the averaging periods in months.
        ndsi_threshold: NDSI values below this are set to 0.
        registration: ``none`` (scenes as delivered, already on one map grid) or
            ``ecc`` (ECC homography to a template, as in 2023).
        ecc_max_iter: Maximum ECC iterations.
        ecc_eps: ECC convergence threshold.
    """

    roi: tuple[int, int, int, int]
    period_months: int
    ndsi_threshold: float
    registration: str
    ecc_max_iter: int
    ecc_eps: float


@dataclass(frozen=True)
class SequenceConfig:
    """Patch sequence settings.

    Attributes:
        patch_size: Side length of a square patch in pixels.
        stride: Step between neighbouring patches in pixels.
        window: Number of input scenes, equal to the number of target scenes.
    """

    patch_size: int
    stride: int
    window: int


@dataclass(frozen=True)
class SplitConfig:
    """Split settings.

    Attributes:
        n_test_scenes: Number of last scenes reserved for the temporal test set.
        val_col_start: First pixel column of the validation block.
        paper_test_frac: Test share of the paper's random split.
        paper_val_frac: Validation share of the training part of the paper's split.
    """

    n_test_scenes: int
    val_col_start: int
    paper_test_frac: float
    paper_val_frac: float


@dataclass(frozen=True)
class ModelConfig:
    """Model settings.

    Attributes:
        name: One of ``sa_lstm``, ``lstm``, ``convlstm``.
        enc_layers: LSTM encoder layers.
        dec_layers: LSTM decoder layers (LSTM encoder-decoder only).
        hidden_size: LSTM hidden size.
        dropout: Dropout between LSTM layers and in the attention.
        heads: Attention heads (SA-LSTM-H only).
        convlstm_hidden: Hidden channels per ConvLSTM layer.
    """

    name: str
    enc_layers: int
    dec_layers: int
    hidden_size: int
    dropout: float
    heads: int
    convlstm_hidden: list[int]


@dataclass(frozen=True)
class TrainConfig:
    """Training settings.

    Attributes:
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        batch_size: Batch size.
        epochs: Number of epochs.
        grad_clip: Gradient clipping by value.
        num_workers: DataLoader workers.
        device: ``auto``, ``cpu`` or a torch device string.
    """

    learning_rate: float
    weight_decay: float
    batch_size: int
    epochs: int
    grad_clip: float
    num_workers: int
    device: str


@dataclass(frozen=True)
class WandbConfig:
    """Weights & Biases settings.

    Attributes:
        project: W&B project.
        group: W&B group of the runs.
        mode: ``online``, ``offline`` or ``disabled``.
    """

    project: str
    group: str
    mode: str


@dataclass(frozen=True)
class Config:
    """Complete run configuration.

    Attributes:
        data: Download settings.
        preprocess: Preprocessing settings.
        sequences: Patch sequence settings.
        split: Split settings.
        model: Model settings.
        train: Training settings.
        wandb: W&B settings.
        seed: Random seed.
    """

    data: DataConfig
    preprocess: PreprocessConfig
    sequences: SequenceConfig
    split: SplitConfig
    model: ModelConfig
    train: TrainConfig
    wandb: WandbConfig
    seed: int


def _build(cls: type[T], values: dict[str, Any], section: str) -> T:
    """Builds a dataclass from a mapping and rejects unknown or missing keys.

    Args:
        cls: Dataclass to build.
        values: Mapping from the YAML file.
        section: Name of the section, for error messages.

    Returns:
        The dataclass instance. Lists that the dataclass types as tuples are converted.

    Raises:
        ValueError: If a key is unknown or missing.
    """
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown key(s) in {section}: {sorted(unknown)}")
    missing = set(fields) - set(values)
    if missing:
        raise ValueError(f"Missing key(s) in {section}: {sorted(missing)}")
    converted = {
        name: tuple(value) if str(fields[name].type).startswith("tuple") else value
        for name, value in values.items()
    }
    return cls(**converted)


def load_config(path: Path) -> Config:
    """Loads a run configuration from a YAML file.

    Args:
        path: Path to the YAML file.

    Returns:
        The configuration.

    Raises:
        ValueError: If a key is unknown or missing.
    """
    raw = yaml.safe_load(Path(path).read_text())
    sections = {
        "data": DataConfig,
        "preprocess": PreprocessConfig,
        "sequences": SequenceConfig,
        "split": SplitConfig,
        "model": ModelConfig,
        "train": TrainConfig,
        "wandb": WandbConfig,
    }
    unknown = set(raw) - set(sections) - {"seed"}
    if unknown:
        raise ValueError(f"Unknown key(s) at top level: {sorted(unknown)}")
    built = {name: _build(cls, raw[name], name) for name, cls in sections.items()}
    return Config(seed=int(raw["seed"]), **built)
