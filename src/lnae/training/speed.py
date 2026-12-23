"""Speed and memory probes. Run these alone: concurrent GPU jobs distort them."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import torch


def median_ms(step: Callable[[], object], device: str, warmup: int = 10, repeats: int = 50) -> float:
    """Median wall time of one synchronised call, in milliseconds."""
    times = []
    for i in range(warmup + repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        step()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def peak_mib(step: Callable[[], object]) -> float:
    """Peak tensor memory of one call on the GPU, including what is already allocated."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20
