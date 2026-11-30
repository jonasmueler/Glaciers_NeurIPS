"""Tests for the models: shapes, size, and equality with the 2023 implementations."""

import pytest
import torch
from torch import nn

from glaciers.baselines import persistence
from glaciers.models.convlstm import ConvLSTMPredictor
from glaciers.models.lstm import LSTMEncDec
from glaciers.models.sa_lstm import SALSTM
from tests.reference import legacy_convlstm, legacy_lstm, legacy_sa_lstm


def _copy_weights(src: nn.Module, dst: nn.Module) -> None:
    """Copies parameters by position; both models must define them in the same order."""
    src_state, dst_keys = src.state_dict(), list(dst.state_dict())
    assert len(src_state) == len(dst_keys)
    mapped = {}
    for key, value in zip(dst_keys, src_state.values(), strict=True):
        assert dst.state_dict()[key].shape == value.shape, key
        mapped[key] = value
    dst.load_state_dict(mapped)


def _pair(name: str) -> tuple[nn.Module, nn.Module]:
    """Builds a legacy model and its new counterpart with the same weights."""
    torch.manual_seed(0)
    if name == "sa_lstm":
        legacy = legacy_sa_lstm.LSTM(1, 1, 2500, 2500, 0.1, 5, "cpu")
        new = SALSTM(enc_layers=1)
    elif name == "lstm":
        legacy = legacy_lstm.LSTM(1, 1, 2500, 2500, 0.1, "cpu")
        new = LSTMEncDec(enc_layers=1, dec_layers=1)
    else:
        legacy = legacy_convlstm.ConvLSTMPredictor([4, 4, 4, 4, 4, 4])
        new = ConvLSTMPredictor([4, 4, 4, 4, 4, 4])
    _copy_weights(legacy, new)
    return legacy.eval(), new.eval()


def test_sa_lstm_param_count() -> None:
    """The paper's SA-LSTM-H has 200,072,500 parameters."""
    model = SALSTM()
    assert sum(p.numel() for p in model.parameters()) == 200_072_500


@pytest.mark.parametrize("teacher_forcing", [False, True])
@pytest.mark.parametrize(
    "model",
    [
        lambda: SALSTM(enc_layers=1),
        lambda: LSTMEncDec(enc_layers=1, dec_layers=1),
        lambda: ConvLSTMPredictor([4, 4, 4, 4, 4, 4]),
    ],
    ids=["sa_lstm", "lstm", "convlstm"],
)
def test_shapes(model: object, teacher_forcing: bool) -> None:
    """Every model maps (B, 4, 50, 50) to (B, 4, 50, 50)."""
    x, y = torch.rand(2, 4, 50, 50), torch.rand(2, 4, 50, 50)
    out = model()(x, y, teacher_forcing=teacher_forcing)
    assert out.shape == (2, 4, 50, 50)


@pytest.mark.parametrize("teacher_forcing", [False, True])
@pytest.mark.parametrize("name", ["sa_lstm", "lstm", "convlstm"])
def test_matches_legacy(name: str, teacher_forcing: bool) -> None:
    """With the same weights and input, the new model computes what the 2023 model computed."""
    legacy, new = _pair(name)
    torch.manual_seed(1)
    x, y = torch.rand(2, 4, 50, 50), torch.rand(2, 4, 50, 50)
    with torch.no_grad():
        expected = legacy(x, y, training=teacher_forcing)
        got = new(x, y, teacher_forcing=teacher_forcing)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)


def test_persistence() -> None:
    """The baseline repeats the last input scene."""
    x = torch.rand(3, 4, 50, 50)
    out = persistence(x)
    assert out.shape == (3, 4, 50, 50)
    for t in range(4):
        torch.testing.assert_close(out[:, t], x[:, -1])
