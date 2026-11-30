"""LSTM encoder-decoder baseline."""

from __future__ import annotations

import torch
from torch import nn


class LSTMEncDec(nn.Module):
    """LSTM encoder-decoder over flattened patches.

    The encoder's last output and state start the decoder, which predicts one
    patch per step and feeds it (or, with teacher forcing, the true patch)
    back in. This is the computation of the 2023 code, unchanged.

    Args:
        enc_layers: Encoder layers.
        dec_layers: Decoder layers; must equal ``enc_layers``.
        hidden_size: Hidden size; must equal ``input_size``.
        input_size: Length of a flattened patch.
        dropout: Dropout between LSTM layers.
        patch_size: Side length of a patch.
        horizon: Number of predicted scenes.

    Raises:
        ValueError: If the layer counts or the sizes differ.
    """

    def __init__(
        self,
        enc_layers: int = 3,
        dec_layers: int = 3,
        hidden_size: int = 2500,
        input_size: int = 2500,
        dropout: float = 0.1,
        patch_size: int = 50,
        horizon: int = 4,
    ) -> None:
        """Builds the layers."""
        super().__init__()
        if enc_layers != dec_layers:
            raise ValueError("the decoder starts from the encoder state: enc_layers == dec_layers")
        if hidden_size != input_size:
            raise ValueError("decoder outputs are fed back as inputs: hidden == input")
        self.patch_size = patch_size
        self.horizon = horizon
        self.encoder = nn.LSTM(
            input_size,
            hidden_size,
            enc_layers,
            batch_first=True,
            dropout=dropout if enc_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size,
            hidden_size,
            dec_layers,
            batch_first=True,
            dropout=dropout if dec_layers > 1 else 0.0,
        )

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
        enc_out, state = self.encoder(x.flatten(2))
        step = enc_out[:, -1:]
        targets = y.flatten(2) if y is not None else None
        out = []
        for i in range(self.horizon):
            step, state = self.decoder(step, state)
            out.append(step)
            if teacher_forcing:
                step = targets[:, i : i + 1]
        return torch.cat(out, dim=1).reshape(batch, self.horizon, self.patch_size, self.patch_size)
