"""Finds parts that others bury, and how much louder they need to be."""

from __future__ import annotations

import torch
from torch import Tensor

BANDS = (60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000)
AUDIBLE = -9.0  # dB against everything else in a part's clearest band
WANTED = -6.0


def band_power(audio: Tensor, rate: int) -> Tensor:
    """Mean power of [T] or [2, T] in each of the bands, whole-file."""
    spectrum = torch.fft.rfft(audio.reshape(-1, audio.shape[-1])).abs().square().sum(0)
    frequency = torch.fft.rfftfreq(audio.shape[-1], 1 / rate)
    edges = torch.bucketize(frequency, torch.tensor(BANDS, dtype=frequency.dtype))
    power = torch.zeros(len(BANDS) + 1).index_add_(0, edges, spectrum.float())
    return power[1:-1] * 2 / audio.shape[-1] ** 2


def clearest(own: Tensor, rest: Tensor) -> float:
    """dB between a part and all others in the band where it stands out most, among those that carry it."""
    carries = own > 0.1 * own.sum()
    return float((10 * torch.log10((own + 1e-12) / (rest + 1e-12)))[carries].max()) if own.sum() > 0 else 0.0


def buried(parts: dict[str, Tensor], sections: list[tuple[str, int, int]], volumes: dict[str, float],
           rate: int) -> list[str]:
    """One line for every part that is hard to hear in a section. `parts` as they stand in the mix."""
    lines = []
    for section, start, end in dict((s[0], s) for s in reversed(sections)).values():
        heard = {name: audio[..., start:end] for name, audio in parts.items() if audio.shape[-1] > start}
        powers = {name: band_power(a, rate) for name, a in heard.items() if a.shape[-1] > rate // 10 and a.any()}
        total = sum(powers.values()) if powers else None
        for name, own in powers.items():
            if own.sum() < 1e-4 * total.sum():
                continue  # only the ringing end of an earlier section
            level = clearest(own, total - own)
            if level < AUDIBLE:
                volume = min(2.0, volumes[name] * 10 ** ((WANTED - level) / 20))
                lines.append(f"part {name} is buried in section {section} ({level:.0f} dB in its clearest band); "
                             f"try volume {volume:.2f} instead of {volumes[name]:g}, or thin out what covers it")
    return lines
