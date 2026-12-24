"""White noise and time-varying filtered noise."""

from __future__ import annotations

import torch
from torch import Tensor


def white_noise(
    batch: int, n_samples: int, generator: torch.Generator, device: torch.device | str = "cpu"
) -> Tensor:
    """Uniform white noise in [-1, 1), shape [B, T].

    Drawn on the generator's device and then moved, so a CPU generator gives identical
    noise whichever device synthesises.
    """
    noise = torch.rand(batch, n_samples, generator=generator, device=generator.device)
    return (noise * 2 - 1).to(device)


def filtered_noise(
    noise: Tensor, magnitudes: Tensor, tail: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Filter noise [B, F * hop] with one linear-phase FIR per frame.

    `magnitudes` [B, F, M] samples the response at M points from 0 Hz to Nyquist. The
    filter has 2 * (M - 1) taps and therefore delays output by M - 1 samples. The second
    return value is the ringing tail: pass it to the next block for seamless streaming.
    """
    batch, n_frames, n_bands = magnitudes.shape
    if noise.shape[1] % n_frames:
        raise ValueError("noise length must be a multiple of the frame count")
    hop, taps = noise.shape[1] // n_frames, 2 * (n_bands - 1)
    window = torch.hann_window(taps, device=noise.device, dtype=noise.dtype)
    impulse = torch.fft.irfft(magnitudes.to(torch.complex64), n=taps).roll(n_bands - 1, -1) * window

    size = hop + taps
    spectrum = torch.fft.rfft(noise.unflatten(1, (n_frames, hop)), n=size)
    frames = torch.fft.irfft(spectrum * torch.fft.rfft(impulse, n=size), n=size)
    length = n_frames * hop
    out = torch.nn.functional.fold(
        frames.transpose(1, 2), (1, length + taps), (1, size), stride=(1, hop)
    ).view(batch, -1)
    if tail is not None:
        out = out + torch.nn.functional.pad(tail, (0, out.shape[1] - tail.shape[1]))
    return out[:, :length], out[:, length:]


def band_pass(audio: Tensor, low: float, high: float, rate: int) -> Tensor:
    """Zero-phase filter along the last axis with edges at `low` and `high` Hz (half amplitude).

    The edges are smooth, about 50 dB per octave. The filter is circular, so sound at one end can
    leak a little into the other.
    """
    frequency = torch.fft.rfftfreq(audio.shape[-1], 1 / rate).clamp_min(1.0)
    gain = torch.sigmoid(12 * torch.log2(frequency / low)) * torch.sigmoid(12 * torch.log2(high / frequency))
    return torch.fft.irfft(torch.fft.rfft(audio) * gain, audio.shape[-1])
