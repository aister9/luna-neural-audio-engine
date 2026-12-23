"""FourierKAN: every input-output edge is a learnable truncated Fourier series.

    y_j = b_j + sum_i sum_k [ A_jik cos(k x_i) + B_jik sin(k x_i) ],  k = 1..K

The basis depends only on (i, k), so it is computed once per input and shared by all
outputs; aggregation is then a single matrix product. The largest intermediate is
[..., in * 2K], never [batch, out, in, K].
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from lnae.models.common import InputNormalizer


class FourierKANLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        order: int,
        generator: torch.Generator,
        init_decay: float = 1.0,
    ) -> None:
        super().__init__()
        k = torch.arange(1, order + 1, dtype=torch.float32)
        self.register_buffer("k", k, persistent=False)
        # Coefficients fall as k^-init_decay so the initial function is smooth. Since
        # cos^2 + sin^2 = 1, this scale gives unit output variance for any input.
        scale = k**-init_decay / torch.sqrt(in_features * (k ** (-2 * init_decay)).sum())
        # Columns are ordered (input, cos/sin, k) to match `basis`.
        weight = torch.randn(out_features, in_features, 2, order, generator=generator) * scale
        self.weight = nn.Parameter(weight.flatten(1))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def basis(self, x: Tensor) -> Tensor:
        """[..., in] -> [..., in * 2K]"""
        angles = x.unsqueeze(-1) * self.k
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).flatten(-2)

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.linear(self.basis(x), self.weight, self.bias)


class FourierKAN(nn.Module):
    """`hidden_layers` activations of size `width`, i.e. hidden_layers + 1 KAN layers.

    Inputs are normalised to [-pi/2, pi/2], half of the lowest basis period. Spanning a
    full period would force the first and last input values to share one output.
    """

    def __init__(
        self,
        input_ranges: list[tuple[float, float]],
        out_features: int,
        width: int = 64,
        hidden_layers: int = 3,
        order: int = 16,
        seed: int = 0,
        init_decay: float = 1.0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.normalize = InputNormalizer(input_ranges)
        sizes = [len(input_ranges), *[width] * hidden_layers, out_features]
        self.layers = nn.ModuleList(
            FourierKANLayer(a, b, order, generator, init_decay)
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.normalize(x) * (math.pi / 2)
        for layer in self.layers:
            x = layer(x)
        return x
