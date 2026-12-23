"""Estimate synthesis parameters from a recorded note of roughly known pitch."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from lnae.dsp import SynthConfig


@dataclass
class NoteAnalysis:
    """Control-rate estimates with F = samples / hop + 1 frames."""

    f0: float  # Hz, energy-weighted mean over the note
    track: Tensor  # [F] pitch in Hz, smoothed over about 60 ms; f0 where the note is silent
    wobble_cents: float  # energy-weighted standard deviation of the unsmoothed pitch around f0
    amplitudes: Tensor  # [F, K] harmonic amplitudes including the envelope
    reliable: Tensor  # [F, K] bool: the harmonic stands clear of the noise around it
    noise: Tensor  # [F, M] noise-filter magnitudes including the envelope


def _frames(audio: Tensor, size: int, hop: int) -> Tensor:
    """Frames [F, size] centred on the control-frame instants; silence outside the note."""
    padded = torch.nn.functional.pad(audio, (size // 2, size - size // 2))
    return padded.unfold(0, size, hop)[: len(audio) // hop + 1]


def _fit_harmonics(audio: Tensor, f0: float, synth: SynthConfig, periods: float) -> tuple[Tensor, Tensor]:
    """Windowed least-squares fit of all harmonics below Nyquist, solved once per note.

    Returns complex amplitudes [F, K] with the phase of a steady tone at f0 removed, and the
    power each one picks up from white noise of unit variance [K].
    """
    count = min(synth.n_harmonics, math.ceil(synth.sample_rate / 2 / f0) - 1)
    size = 2 * round(max(periods * synth.sample_rate / f0, 0.012 * synth.sample_rate) / 2)
    time = (torch.arange(size, dtype=torch.float64, device=audio.device) - size // 2) / synth.sample_rate
    k = torch.arange(1, count + 1, dtype=torch.float64, device=audio.device)
    angle = 2 * math.pi * f0 * time[:, None] * k
    basis = torch.cat([angle.cos(), angle.sin()], dim=1)
    window = torch.hann_window(size, dtype=torch.float64, device=audio.device)[:, None]
    solver = torch.linalg.pinv(basis * window) * window.T
    a, b = (_frames(audio.double(), size, synth.hop) @ solver.T).chunk(2, dim=1)
    centre = torch.arange(len(a), dtype=torch.float64, device=audio.device) * synth.hop / synth.sample_rate
    steady = torch.polar(torch.ones(()).double().to(audio.device), -2 * math.pi * f0 * centre[:, None] * k)
    picked_up = solver.square().sum(1)
    return torch.complex(a, -b) * steady, picked_up[:count] + picked_up[count:]


def _pitch_deviation(fit: Tensor, synth: SynthConfig) -> tuple[Tensor, Tensor]:
    """Deviation from the assumed f0 in Hz for each frame step, and its weight."""
    k = torch.arange(1, fit.shape[1] + 1, device=fit.device)[:12]
    step = fit[1:, :12] * fit[:-1, :12].conj()
    weight = step.abs() * k**2
    each = step.angle() / (2 * math.pi * k * synth.hop / synth.sample_rate)
    total = weight.sum(1)
    return (each * weight).sum(1) / total.clamp_min(1e-20), total


def _noise_bands(audio: Tensor, f0: float, synth: SynthConfig) -> Tensor:
    """Noise magnitudes [F, M] from the spectrum between the harmonics."""
    size = 2 * round(max(8 * synth.sample_rate / f0, 512) / 2)
    window = torch.hann_window(size, dtype=torch.float64, device=audio.device)
    power = torch.fft.rfft(_frames(audio.double(), size, synth.hop) * window).abs().square()
    frequency = torch.arange(power.shape[1], device=audio.device) * synth.sample_rate / size
    nearest = (frequency / f0).round().clamp_min(0) * f0
    between = (frequency - nearest).abs() > 2.9 * synth.sample_rate / size
    spacing = synth.sample_rate / 2 / (synth.n_noise_bands - 1)
    centres = torch.arange(synth.n_noise_bands, device=audio.device) * spacing
    weight = (1 - (frequency[:, None] - centres).abs() / spacing).clamp_min(0) * between[:, None]
    density = power @ weight.double() / (weight.sum(0).clamp_min(1e-9) * window.square().sum())
    return (3 * density).sqrt()  # uniform noise in [-1, 1) has variance 1/3


def analyse_note(audio: Tensor, f0: float, synth: SynthConfig, periods: float = 3.0) -> NoteAnalysis:
    """Analyse one note [T]. `f0` may be a few percent off; the estimate is refined."""
    for _ in range(3):
        fit, _ = _fit_harmonics(audio, f0, synth, periods)
        deviation, weight = _pitch_deviation(fit, synth)
        f0 += float((deviation * weight).sum() / weight.sum())
    fit, picked_up = _fit_harmonics(audio, f0, synth, periods)
    deviation, weight = _pitch_deviation(fit, synth)
    cents = 1200 * torch.log2((1 + deviation / f0).clamp(0.5, 2))
    mean = (cents * weight).sum() / weight.sum()
    wobble = ((cents - mean).square() * weight).sum() / weight.sum()

    # Average numerator and denominator separately, so quiet frames follow loud neighbours.
    kernel = torch.hann_window(2 * round(0.06 * synth.control_rate) + 1, periodic=False,
                               dtype=torch.float64, device=audio.device)[None, None]
    prior = 1e-4 * weight.max()  # pulls silence towards f0

    def smooth(x: Tensor) -> Tensor:
        return torch.nn.functional.conv1d(x[None, None], kernel, padding=kernel.shape[-1] // 2)[0, 0]

    steps = f0 + smooth(deviation.clamp(-0.06 * f0, 0.06 * f0) * weight) / (smooth(weight) + prior)
    track = torch.cat([steps[:1], (steps[1:] + steps[:-1]) / 2, steps[-1:]])  # steps -> fence posts

    noise = _noise_bands(audio, f0, synth)
    # Remove the power that the fit picks up from the noise around each harmonic.
    position = torch.arange(1, fit.shape[1] + 1, device=audio.device) * f0 / synth.sample_rate * 2
    band = (position * (synth.n_noise_bands - 1)).round().long()
    excess = noise[:, band].square() / 3 * picked_up
    power = fit.abs().square()
    padding = (0, synth.n_harmonics - fit.shape[1])
    amplitudes = torch.nn.functional.pad((power - excess).clamp_min(0).sqrt(), padding)
    reliable = torch.nn.functional.pad(power > 10 * excess, padding)
    return NoteAnalysis(f0, track.float(), float(wobble.sqrt()), amplitudes.float(), reliable, noise.float())
