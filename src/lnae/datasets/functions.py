"""Analytic 1-D signals on t in [0, 1] for function-approximation tests."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor


def _sin(cycles: Tensor) -> Tensor:
    return torch.sin(2 * math.pi * cycles)


def _harmonic(t: Tensor) -> Tensor:
    return sum((_sin(5 * k * t) / k for k in range(1, 7)), torch.zeros_like(t)) / 1.5


def _time_varying(t: Tensor) -> Tensor:
    parts = (_sin(5 * k * t) / k * torch.exp(-k * t) for k in range(1, 7))
    return sum(parts, torch.zeros_like(t))


SIGNALS: dict[str, Callable[[Tensor], Tensor]] = {
    "sine": lambda t: _sin(8 * t),
    "harmonic": _harmonic,
    "amplitude_modulated": lambda t: (1 + 0.8 * _sin(2 * t)) / 1.8 * _sin(20 * t),
    "frequency_modulated": lambda t: _sin(12 * t + 1.0 * _sin(2 * t)),
    "time_varying_harmonic": _time_varying,
}


def make_splits(name: str, n: int, seed: int) -> dict[str, tuple[Tensor, Tensor]]:
    """Disjoint random train/val/test coordinates [n, 1], identical for a given seed."""
    generator = torch.Generator().manual_seed(seed)
    points = torch.rand(3 * n, 1, generator=generator)
    names = ("train", "val", "test")
    return {
        s: (points[i * n : (i + 1) * n], SIGNALS[name](points[i * n : (i + 1) * n]))
        for i, s in enumerate(names)
    }
