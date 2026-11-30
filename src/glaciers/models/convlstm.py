"""ConvLSTM encoder-decoder baseline.

The ConvLSTM cell and layer stack follow ndrplz/ConvLSTM_pytorch
(https://github.com/ndrplz/ConvLSTM_pytorch), used under the MIT License:

    MIT License

    Copyright (c) 2017 Andrea Palazzi

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    """One ConvLSTM cell.

    Args:
        input_dim: Input channels.
        hidden_dim: Hidden channels.
        kernel_size: Convolution kernel size.
    """

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3) -> None:
        """Builds the gate convolution."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(
            input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=kernel_size // 2
        )

    def forward(
        self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs one time step.

        Args:
            x: Input of shape (B, input_dim, H, W).
            state: Hidden and cell state, each (B, hidden_dim, H, W).

        Returns:
            The next hidden and cell state.
        """
        h, c = state
        i, f, o, g = torch.split(self.conv(torch.cat([x, h], dim=1)), self.hidden_dim, dim=1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTM(nn.Module):
    """A stack of ConvLSTM cells over a sequence.

    Args:
        input_dim: Input channels.
        hidden_dims: Hidden channels per layer.
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int]) -> None:
        """Builds the cells."""
        super().__init__()
        dims = [input_dim, *hidden_dims]
        self.cell_list = nn.ModuleList(
            [ConvLSTMCell(dims[i], dims[i + 1]) for i in range(len(hidden_dims))]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs the stack over a sequence, starting from zero states.

        Args:
            x: Sequence of shape (B, T, C, H, W).

        Returns:
            Outputs of the last layer for all steps (B, T, C_last, H, W) and its last hidden state.
        """
        b, t, _, height, width = x.shape
        layer_input = x
        h = x.new_zeros(0)
        for cell in self.cell_list:
            h = x.new_zeros(b, cell.hidden_dim, height, width)
            c = torch.zeros_like(h)
            outputs = []
            for step in range(t):
                h, c = cell(layer_input[:, step], (h, c))
                outputs.append(h)
            layer_input = torch.stack(outputs, dim=1)
        return layer_input, h


class ConvLSTMPredictor(nn.Module):
    """ConvLSTM encoder-decoder with a convolutional read-out.

    The first three entries of ``hidden_dims`` are the encoder layers, the
    others the decoder layers. The decoder runs once over the encoder outputs
    and then on its own last hidden state for each further step. The 2023
    code accepted targets for teacher forcing but never used them; so does
    this version. The computation is unchanged.

    Args:
        hidden_dims: Six hidden channel counts; entries 2 and 3, and entries 3
            and 5, must be equal.
        horizon: Number of predicted scenes.

    Raises:
        ValueError: If the channel counts do not chain.
    """

    def __init__(self, hidden_dims: Sequence[int], horizon: int = 4) -> None:
        """Builds encoder, decoder and read-out."""
        super().__init__()
        hidden_dims = list(hidden_dims)
        if hidden_dims[2] != hidden_dims[3] or hidden_dims[3] != hidden_dims[-1]:
            raise ValueError("hidden_dims must satisfy dims[2] == dims[3] == dims[-1]")
        self.horizon = horizon
        self.encoder = ConvLSTM(1, hidden_dims[:3])
        self.decoder = ConvLSTM(hidden_dims[3], hidden_dims[3:])
        self.conv = nn.Conv2d(hidden_dims[-1], 1, 3, padding=1)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor | None = None, teacher_forcing: bool = False
    ) -> torch.Tensor:
        """Predicts the next ``horizon`` scenes.

        Args:
            x: Input patches of shape (B, T, H, W).
            y: Unused, accepted for a common model interface.
            teacher_forcing: Unused, accepted for a common model interface.

        Returns:
            Predicted patches of shape (B, horizon, H, W).
        """
        seq, _ = self.encoder(x.unsqueeze(2))
        out = []
        for _ in range(self.horizon):
            _, h = self.decoder(seq)
            seq = h.unsqueeze(1)
            out.append(h)
        return torch.stack([self.conv(h) for h in out], dim=1).squeeze(2)
