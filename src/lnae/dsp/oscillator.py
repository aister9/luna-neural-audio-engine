"""Phase-continuous oscillators and band-limited additive synthesis.

Phase is measured in cycles, not radians, and is kept in FP32. A plain FP32 cumsum
loses precision as phase grows, and harmonic k multiplies that error by k, so
accumulation is hierarchical and wrapped to [0, 1) at every level.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

_CHUNK = 64


def wrap(cycles: Tensor) -> Tensor:
    """Wrap phase to [0, 1); the gradient passes through unchanged."""
    return cycles - torch.floor(cycles.detach())


def wrapped_cumsum(x: Tensor) -> Tensor:
    """Cumulative sum modulo 1 along the last axis, with bounded intermediate values."""
    n = x.shape[-1]
    if n <= _CHUNK:
        return wrap(torch.cumsum(x, dim=-1))
    pad = -n % _CHUNK
    chunks = torch.nn.functional.pad(x, (0, pad)).unflatten(-1, (-1, _CHUNK))
    inner = torch.cumsum(chunks, dim=-1)
    totals = wrapped_cumsum(wrap(inner[..., -1]))
    offsets = torch.nn.functional.pad(totals[..., :-1], (1, 0))
    return wrap(inner + offsets.unsqueeze(-1)).flatten(-2)[..., :n]


def accumulate_phase(
    frequency: Tensor, sample_rate: int, initial_phase: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Integrate frequency [B, T] in Hz to phase [B, T] in cycles.

    The first sample sits exactly at `initial_phase`. The second return value is the
    phase of the sample after the block: pass it to the next block for continuity.
    """
    if frequency.dtype != torch.float32:
        raise TypeError(f"phase accumulation requires float32, got {frequency.dtype}")
    if initial_phase is None:
        initial_phase = frequency.new_zeros(frequency.shape[0])
    end = wrap(wrapped_cumsum(frequency / sample_rate) + initial_phase.unsqueeze(-1))
    phase = torch.cat([wrap(initial_phase).unsqueeze(-1), end[..., :-1]], dim=-1)
    return phase, end[..., -1]


def sine_oscillator(
    frequency: Tensor,
    amplitude: Tensor | float,
    sample_rate: int,
    initial_phase: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sine at [B, T]; samples whose frequency reaches Nyquist are silenced."""
    phase, final_phase = accumulate_phase(frequency, sample_rate, initial_phase)
    audible = (frequency.detach().abs() < sample_rate / 2).to(frequency.dtype)
    return torch.sin(2 * math.pi * phase) * amplitude * audible, final_phase


def nyquist_mask(f0: Tensor, n_harmonics: int, sample_rate: int) -> Tensor:
    """[...] -> [..., K]: 1 where harmonic k * f0 is strictly below Nyquist, else 0."""
    k = torch.arange(1, n_harmonics + 1, device=f0.device, dtype=f0.dtype)
    return (f0.detach().unsqueeze(-1) * k < sample_rate / 2).to(f0.dtype)


def additive_synth(
    f0: Tensor,
    amplitudes: Tensor,
    sample_rate: int,
    initial_phase: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sum harmonics of audio-rate f0 [B, T] with audio-rate amplitudes [B, T, K].

    Negative amplitudes are allowed and invert a harmonic's phase.
    """
    n_harmonics = amplitudes.shape[-1]
    phase, final_phase = accumulate_phase(f0, sample_rate, initial_phase)
    k = torch.arange(1, n_harmonics + 1, device=f0.device, dtype=f0.dtype)
    harmonics = torch.sin(2 * math.pi * wrap(phase.unsqueeze(-1) * k))
    masked = amplitudes * nyquist_mask(f0, n_harmonics, sample_rate)
    return (harmonics * masked).sum(dim=-1), final_phase


def waveform_amplitudes(kind: str, n_harmonics: int, device: torch.device | str = "cpu") -> Tensor:
    """Fourier-series sine amplitudes [K] for a unit-amplitude classic waveform."""
    k = torch.arange(1, n_harmonics + 1, device=device, dtype=torch.float32)
    odd = (k % 2 == 1).float()
    if kind == "sine":
        return (k == 1).float()
    if kind == "sawtooth":
        return 2 / math.pi * (2 * odd - 1) / k
    if kind == "square":
        return 4 / math.pi * odd / k
    if kind == "triangle":
        sign = 1 - 2 * (((k - 1) / 2) % 2)
        return 8 / math.pi**2 * odd * sign / k**2
    raise ValueError(f"unknown waveform: {kind}")
