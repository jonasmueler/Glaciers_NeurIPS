"""SA-LSTM-H: LSTM encoder with a multi-head self-attention decoder (paper's model)."""

from __future__ import annotations

import torch
from torch import nn


class SALSTM(nn.Module):
    """LSTM encoder with a multi-head self-attention decoder.

    Each 50 x 50 patch is flattened to a 2,500-vector. The LSTM encodes the
    input sequence; the decoder applies self-attention to the encoder outputs,
    flattens them and maps them with a linear layer to the next patch. The new
    patch (or, with teacher forcing, the true one) is appended, and the last
    ``window`` vectors are encoded again before the next step. This is the
    computation of the 2023 code, unchanged.

    Args:
        enc_layers: LSTM encoder layers.
        hidden_size: LSTM hidden size; must equal ``input_size``.
        input_size: Length of a flattened patch.
        dropout: Dropout between LSTM layers and in the attention.
        heads: Attention heads.
        patch_size: Side length of a patch.
        horizon: Number of predicted scenes, equal to the input length.

    Raises:
        ValueError: If ``hidden_size`` differs from ``input_size``.
    """

    def __init__(
        self,
        enc_layers: int = 3,
        hidden_size: int = 2500,
        input_size: int = 2500,
        dropout: float = 0.1,
        heads: int = 5,
        patch_size: int = 50,
        horizon: int = 4,
    ) -> None:
        """Builds the layers."""
        super().__init__()
        if hidden_size != input_size:
            raise ValueError("SA-LSTM-H feeds encoder outputs back as inputs: hidden == input")
        self.patch_size = patch_size
        self.horizon = horizon
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=enc_layers,
            batch_first=True,
            dropout=dropout if enc_layers > 1 else 0.0,
        )
        self.attention = nn.MultiheadAttention(input_size, heads, dropout, batch_first=True)
        self.linear = nn.Linear(horizon * input_size, input_size)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a sequence of flattened patches.

        Args:
            x: Tensor of shape (B, T, input_size).

        Returns:
            Encoder outputs of shape (B, T, hidden_size).
        """
        out, _ = self.encoder(x)
        return out

    def forward(
        self, x: torch.Tensor, y: torch.Tensor | None = None, teacher_forcing: bool = False
    ) -> torch.Tensor:
        """Predicts the next ``horizon`` patches.

        Args:
            x: Input patches of shape (B, horizon, patch, patch).
            y: Target patches of the same shape; required with teacher forcing.
            teacher_forcing: Feed the true previous patch instead of the prediction.

        Returns:
            Predicted patches of shape (B, horizon, patch, patch).

        Raises:
            ValueError: If teacher forcing is requested without ``y``.
        """
        if teacher_forcing and y is None:
            raise ValueError("teacher forcing needs the targets y")
        batch = x.size(0)
        state = self._encode(x.flatten(2))
        targets = y.flatten(2) if y is not None else None
        out = []
        for i in range(self.horizon):
            attended, _ = self.attention(state, state, state)
            pred = self.linear(attended.flatten(1))
            out.append(pred)
            nxt = targets[:, i] if teacher_forcing else pred
            state = self._encode(torch.cat([state, nxt.unsqueeze(1)], dim=1)[:, -self.horizon :])
        return torch.stack(out, dim=1).reshape(
            batch, self.horizon, self.patch_size, self.patch_size
        )
