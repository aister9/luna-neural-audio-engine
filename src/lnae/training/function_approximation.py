"""Phase 2 experiment: fit 1-D signals with parameter-matched networks."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from lnae.datasets.functions import make_splits
from lnae.models import build_matched


@dataclass(frozen=True)
class FunctionConfig:
    width: int = 16
    hidden_layers: int = 2
    order: int = 8
    n_points: int = 1024
    steps: int = 1500
    learning_rates: tuple[float, ...] = (1e-3, 3e-3, 1e-2)
    seeds: tuple[int, ...] = (0, 1, 2)

    def build(self, kind: str, seed: int) -> nn.Module:
        return build_matched(
            kind, [(0.0, 1.0)], 1, self.width, self.hidden_layers, self.order, seed
        )


def nrmse(prediction: Tensor, target: Tensor) -> float:
    """RMS error divided by the target's standard deviation: 1.0 is no better than the mean."""
    return float((prediction - target).square().mean().sqrt() / target.std())


def fit(
    config: FunctionConfig, kind: str, signal: str, lr: float, seed: int, device: str
) -> tuple[nn.Module, dict[str, float]]:
    """Full-batch AdamW with cosine decay; returns the final model and its errors."""
    data = {
        split: (x.to(device), y.to(device))
        for split, (x, y) in make_splits(signal, config.n_points, seed).items()
    }
    model = config.build(kind, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps)
    x, y = data["train"]
    start = time.perf_counter()
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        (model(x) - y).square().mean().backward()
        optimizer.step()
        schedule.step()
    if device == "cuda":
        torch.cuda.synchronize()
    metrics = {"train_seconds": time.perf_counter() - start}
    with torch.no_grad():
        for split, (xs, ys) in data.items():
            metrics[f"{split}_nrmse"] = nrmse(model(xs), ys)
    return model, metrics
