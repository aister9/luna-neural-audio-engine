"""Control networks. None of them generate audio; see lnae.dsp for that."""

from __future__ import annotations

from torch import nn

from lnae.models.common import count_parameters
from lnae.models.fourier_kan import FourierKAN, FourierKANLayer
from lnae.models.mlp import MLP
from lnae.models.siren import SIREN

__all__ = [
    "MLP",
    "MODEL_KINDS",
    "SIREN",
    "FourierKAN",
    "FourierKANLayer",
    "build_matched",
    "count_parameters",
    "matched_width",
]

MODEL_KINDS = ("fourier_kan", "mlp", "siren")


def matched_width(n_in: int, n_out: int, hidden_layers: int, target: int) -> int:
    """Dense-network width whose parameter count is closest to `target`."""

    def count(w: int) -> int:
        return (n_in + 1) * w + (hidden_layers - 1) * (w + 1) * w + (w + 1) * n_out

    width = 1
    while count(width + 1) <= target:
        width += 1
    return min((width, width + 1), key=lambda w: abs(count(w) - target))


def build_matched(
    kind: str,
    input_ranges: list[tuple[float, float]],
    out_features: int,
    kan_width: int,
    hidden_layers: int,
    order: int,
    seed: int,
    init_decay: float = 1.0,
    omega: float = 30.0,
) -> nn.Module:
    """Build a model; baselines are sized to match the FourierKAN described by the arguments."""
    if kind == "fourier_kan":
        return FourierKAN(
            input_ranges, out_features, kan_width, hidden_layers, order, seed, init_decay
        )
    n_in, w = len(input_ranges), kan_width
    edges = n_in * w + (hidden_layers - 1) * w * w + w * out_features
    target = 2 * order * edges + hidden_layers * w + out_features
    width = matched_width(n_in, out_features, hidden_layers, target)
    if kind == "mlp":
        return MLP(input_ranges, out_features, width, hidden_layers, seed)
    if kind == "siren":
        return SIREN(input_ranges, out_features, width, hidden_layers, omega, seed)
    raise ValueError(f"unknown model kind: {kind}")
