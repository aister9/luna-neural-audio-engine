"""Shared model pieces."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class InputNormalizer(nn.Module):
    """Map each input's physical range to [-1, 1]. Ranges travel with the checkpoint."""

    low: Tensor
    high: Tensor

    def __init__(self, ranges: list[tuple[float, float]]) -> None:
        super().__init__()
        if any(high <= low for low, high in ranges):
            raise ValueError(f"empty input range in {ranges}")
        self.register_buffer("low", torch.tensor([r[0] for r in ranges], dtype=torch.float32))
        self.register_buffer("high", torch.tensor([r[1] for r in ranges], dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return 2 * (x - self.low) / (self.high - self.low) - 1


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
