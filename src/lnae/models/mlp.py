"""Plain MLP baseline (SiLU, Xavier initialisation)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from lnae.models.common import InputNormalizer


class MLP(nn.Module):
    def __init__(
        self,
        input_ranges: list[tuple[float, float]],
        out_features: int,
        width: int,
        hidden_layers: int = 3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.normalize = InputNormalizer(input_ranges)
        sizes = [len(input_ranges), *[width] * hidden_layers, out_features]
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, generator=generator)
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.normalize(x)
        for layer in self.layers[:-1]:
            x = nn.functional.silu(layer(x))
        return self.layers[-1](x)
