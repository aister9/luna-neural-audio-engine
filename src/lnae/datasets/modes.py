"""Describe a struck or plucked note as partials that ring and die away, plus shaped noise.

A string, bar or plate is a set of resonances. Each has its own frequency, decay, level and phase on both sides.
They are found with ESPRIT in narrow bands, so nothing is assumed about their frequencies: the partials of a piano are
sharp of the harmonics, those of a glockenspiel have nothing to do with them, and two or three strings that beat
against each other come out as two or three partials.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

SLOWEST = 0.25  # 1/s; 28 s to fall by 60 dB. What seems to last longer is hum or noise
EDGES = (20.0, *(62.5 * 2 ** (i / 2) for i in range(17)), 20000.0)  # Hz, half octaves from 62.5 Hz to 16 kHz
TIMES = (0.0, 0.003, 0.008, 0.02, 0.05, 0.12, 0.3, 0.8, 2.0)  # s, instants at which the noise is measured
FINE = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.055, 0.075, 0.1, 0.14, 0.2, 0.28, 0.38, 0.5, 0.65, 0.85, 1.2, 2.0)  # s, for sections, which rise more slowly
FASTEST = 120.0  # 1/s; faster sounds belong to the noise, because they cannot be followed back to the stroke


def find_partials(audio: Tensor, rate: int, skip: float = 0.015, longest: float = 4.0, width: float = 120.0,
                  order: int = 14, floor: float = 75.0) -> tuple[Tensor, Tensor]:
    """(s, a) of [2, T] that starts with the stroke: the sound is the real part of the sum of a * exp(s * t).

    s [K] holds -decay + 2 pi i frequency, a [2, K] level and phase at the stroke. Bands `floor` dB below the loudest are
    left out. The first `skip` seconds are not looked at.
    """
    audio = audio[:, round(skip * rate) :][:, : round(longest * rate)].double()
    length = audio.shape[1]
    size = 2 ** math.ceil(math.log2(length + rate // 8))
    spectrum = torch.fft.fft(audio, size)
    few = size // round(rate / (2.5 * width))
    few -= few % 2
    slow = few * rate / size  # sample rate within a band
    offsets = torch.fft.fftfreq(few, 1 / few).to(audio.device).round()
    window = torch.sigmoid((0.95 * width - (offsets * rate / size).abs()) / (0.05 * width))
    bands = []
    for band in range(int(0.45 * rate / width)):
        middle = round((band + 0.5) * width * size / rate)
        piece = torch.fft.ifft(spectrum[:, (offsets.long() + middle) % size] * window) * few / size
        bands.append((middle * rate / size, piece[:, 3 : int(length / rate * slow) - 2]))
    levels = 10 * torch.stack([b.abs().square().mean() for _, b in bands]).clamp_min(1e-30).log10()
    found = []
    for (centre, y), level in zip(bands, levels):
        if level < levels.max() - floor or y.shape[1] < 24:
            continue
        span = min(y.shape[1] // 3, 260)
        rows = y.unfold(1, span, 1).reshape(-1, span)
        values, vectors = torch.linalg.eigh(rows.conj().T @ rows)
        values = values.flip(0)
        count = int((values[:order] > 40 * values[span // 2 :].median().clamp_min(1e-30)).sum())
        if count == 0:
            continue
        space = vectors.flip(1)[:, :count].conj()
        turns = torch.linalg.eigvals(torch.linalg.lstsq(space[:-1], space[1:]).solution)
        s = torch.log(turns) * slow
        s = s[(s.real > -FASTEST) & (s.real < 0.3)]
        if not len(s):
            continue
        s = torch.complex(s.real.clamp_max(-SLOWEST), s.imag)
        time = torch.arange(y.shape[1], device=y.device).double() / slow
        a = torch.linalg.lstsq(torch.exp(s * time[:, None]), y.T).solution.T
        inside = s.imag.abs() <= math.pi * width  # the neighbouring bands find the others
        slowly, whole = s[inside], s[inside] + 2j * math.pi * centre
        found.append((whole, 2 * a[:, inside] * torch.exp(-whole * skip - slowly * 3 / slow)))  # back to the stroke
    if not found:
        return torch.zeros(0, dtype=torch.complex128, device=audio.device), torch.zeros(2, 0, dtype=torch.complex128, device=audio.device)
    return torch.cat([s for s, _ in found]), torch.cat([a for _, a in found], 1)


def strongest(s: Tensor, a: Tensor, most: int, share: float = 1e-6) -> tuple[Tensor, Tensor]:
    """The partials with the most energy: at most `most`, and none below `share` of the whole."""
    energy = a.abs().square().sum(0) / (-2 * s.real)
    order = energy.argsort(descending=True)[:most]
    order = order[energy[order] > share * energy.sum()]
    return s[order], a[:, order]


def band_powers(audio: Tensor, rate: int, times: tuple[float, ...] = TIMES) -> Tensor:
    """Mean power of [2, T] in every band of EDGES between the instants of `times`: [2, bands, times]. The last interval lasts as long."""
    size = 2 ** math.ceil(math.log2(audio.shape[1] + rate // 20))
    spectrum = torch.fft.rfft(audio.double(), size)
    hertz = torch.fft.rfftfreq(size, 1 / rate, device=audio.device)
    borders = [round(t * rate) for t in (*times, 2 * times[-1])]
    result = torch.zeros(2, len(EDGES) - 1, len(times), dtype=torch.float64, device=audio.device)
    for i, (low, high) in enumerate(zip(EDGES, EDGES[1:])):
        band = torch.fft.irfft(spectrum * ((hertz >= low) & (hertz < high)), size)[:, : audio.shape[1]]
        for j, (begin, end) in enumerate(zip(borders, borders[1:])):
            piece = band[:, begin:end]
            if piece.shape[1]:
                result[:, i, j] = piece.square().mean(1)
    return result
