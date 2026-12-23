"""SIREN baseline (Sitzmann et al., 2020) with the paper's initialisation."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from lnae.models.common import InputNormalizer


class SIREN(nn.Module):
    def __init__(
        self,
        input_ranges: list[tuple[float, float]],
        out_features: int,
        width: int,
        hidden_layers: int = 3,
        omega: float = 30.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.normalize = InputNormalizer(input_ranges)
        self.omega = omega
        sizes = [len(input_ranges), *[width] * hidden_layers, out_features]
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )
        for i, layer in enumerate(self.layers):
            fan_in = layer.weight.shape[1]
            bound = 1 / fan_in if i == 0 else math.sqrt(6 / fan_in) / omega
            nn.init.uniform_(layer.weight, -bound, bound, generator=generator)
            nn.init.uniform_(layer.bias, -bound, bound, generator=generator)

    def forward(self, x: Tensor) -> Tensor:
        x = self.normalize(x)
        for layer in self.layers[:-1]:
            x = torch.sin(self.omega * layer(x))
        return self.layers[-1](x)
