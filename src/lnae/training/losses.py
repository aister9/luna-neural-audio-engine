"""Training losses."""

from __future__ import annotations

import torch
from torch import Tensor

from lnae.dsp import SynthConfig, SynthParams, nyquist_mask

FFT_SIZES = (2048, 1024, 512, 256, 128)


def stft_magnitude(audio: Tensor, n_fft: int) -> Tensor:
    """Magnitude scaled so that a sine of amplitude A peaks at A."""
    window = torch.hann_window(n_fft, device=audio.device)
    spec = torch.stft(audio, n_fft, n_fft // 4, window=window, return_complex=True)
    return (spec.real.square() + spec.imag.square() + 1e-14).sqrt() * 2 / window.sum()


def _distance(a: Tensor, b: Tensor, scale: Tensor, floor: float) -> Tensor:
    return (a - b).norm() / scale + ((a + floor).log() - (b + floor).log()).abs().mean()


def multi_resolution_stft_loss(
    prediction: Tensor, target: Tensor, floor: float = 1e-4, fft_sizes: tuple[int, ...] = FFT_SIZES
) -> Tensor:
    """Spectral convergence plus log-magnitude L1, averaged over FFT sizes.

    `floor` (-80 dB) stops inaudible residue in silent passages from dominating. With
    noisy signals this is smallest for noise that is too quiet; see `spectral_energy_distance`.
    """
    total = prediction.new_zeros(())
    for n_fft in fft_sizes:
        p, t = stft_magnitude(prediction, n_fft), stft_magnitude(target, n_fft)
        total = total + _distance(p, t, t.norm().clamp_min(1e-4), floor)
    return total / len(fft_sizes)


def spectral_energy_distance(
    first: Tensor, second: Tensor, target: Tensor, floor: float = 1e-4,
    fft_sizes: tuple[int, ...] = FFT_SIZES,
) -> Tensor:
    """The same distance d, corrected for randomness: E d(x, target) - E d(x, x') / 2.

    `first` and `second` are one prediction rendered with independent noise. Subtracting
    their mutual distance stops the loss from rewarding noise that is too quiet. The
    expected value is lowest for the true distribution, where it is above zero.
    """
    total = target.new_zeros(())
    for n_fft in fft_sizes:
        a, b, t = (stft_magnitude(x, n_fft) for x in (first, second, target))
        scale = t.norm().clamp_min(1e-4)
        total = total + (_distance(a, t, scale, floor) + _distance(b, t, scale, floor)
                         - _distance(a, b, scale, floor)) / 2
    return total / len(fft_sizes)


def harmonic_loss(
    prediction: SynthParams, target: SynthParams, synth: SynthConfig, reliable: Tensor | None = None
) -> Tensor:
    """L1 between log10 amplitudes of the harmonics below Nyquist, where the target is `reliable`."""
    mask = nyquist_mask(target.f0, synth.n_harmonics, synth.sample_rate)
    if reliable is not None:
        mask = mask * reliable
    difference = (prediction.harmonics + 1e-5).log10() - (target.harmonics + 1e-5).log10()
    return (difference.abs() * mask).sum() / mask.sum().clamp_min(1)


def noise_loss(prediction: SynthParams, target: SynthParams) -> Tensor:
    """L1 between log10 noise bands while the note sounds.

    Near-silent frames are skipped: their targets are divided by a tiny envelope.
    """
    mask = (target.envelope.unsqueeze(-1) > 1e-3).expand_as(target.noise)
    difference = (prediction.noise + 1e-5).log10() - (target.noise + 1e-5).log10()
    return (difference.abs() * mask).sum() / mask.sum().clamp_min(1)


def envelope_loss(
    prediction: SynthParams, target: SynthParams, frame_weights: Tensor | None = None
) -> Tensor:
    """L1 envelope error, optionally as a weighted mean over frames [B, F]."""
    error = (prediction.envelope - target.envelope).abs()
    if frame_weights is None:
        return error.mean()
    return (error * frame_weights).sum() / frame_weights.sum()


def attack_weights(times: Tensor, weight: float, seconds: float = 0.1) -> Tensor:
    """`weight` during the first `seconds` of the note and 1 afterwards."""
    return torch.where(times < seconds, weight, 1.0)
