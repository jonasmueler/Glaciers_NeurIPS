"""Forecasting models and a factory that builds them from the config."""

from __future__ import annotations

from torch import nn

from glaciers.config import ModelConfig
from glaciers.models.convlstm import ConvLSTMPredictor
from glaciers.models.lstm import LSTMEncDec
from glaciers.models.sa_lstm import SALSTM


def build_model(cfg: ModelConfig) -> nn.Module:
    """Builds the configured model.

    Args:
        cfg: Model settings.

    Returns:
        The model.

    Raises:
        ValueError: If the model name is unknown.
    """
    if cfg.name == "sa_lstm":
        return SALSTM(cfg.enc_layers, cfg.hidden_size, cfg.hidden_size, cfg.dropout, cfg.heads)
    if cfg.name == "lstm":
        return LSTMEncDec(
            cfg.enc_layers, cfg.dec_layers, cfg.hidden_size, cfg.hidden_size, cfg.dropout
        )
    if cfg.name == "convlstm":
        return ConvLSTMPredictor(cfg.convlstm_hidden)
    raise ValueError(f"unknown model {cfg.name!r}")


__all__ = ["ConvLSTMPredictor", "LSTMEncDec", "SALSTM", "build_model"]
