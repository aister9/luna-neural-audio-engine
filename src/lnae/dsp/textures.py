"""Crackling and broken sounds, computed: radio static, an old record, electric arcs, digital faults.

Each fills its written length. The pitch moves the colour (C4 is the normal one) and velocity makes it denser as well as louder.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lnae.dsp.noise import filtered_noise, white_noise
from lnae.dsp.oscillator import wrapped_cumsum

TEXTURES = ("radio", "vinyl", "spark", "zap", "glitch")
_AT_ONCE = 2048  # clicks computed together
_HOP = 512


def _uniform(count: int, low: float, high: float, chance: torch.Generator) -> Tensor:
    return low + (high - low) * torch.rand(count, generator=chance)


def _add_clicks(audio: Tensor, at: Tensor, gain: Tensor, decay: Tensor, hertz: Tensor, rough: float, side: Tensor,
                rate: int, chance: torch.Generator) -> None:
    """Add one short click for every entry of `at` (samples): a tone of `hertz` mixed with noise, dying in `decay` seconds."""
    size = min(audio.shape[1], int(6 * float(decay.max()) * rate) + 2) if len(at) else 0
    time = torch.arange(size) / rate
    for part in torch.arange(len(at)).split(_AT_ONCE):
        body = (1 - rough) * torch.sin(2 * math.pi * hertz[part, None] * time)
        body = (body + rough * torch.randn(len(part), size, generator=chance)) * torch.exp(-time / decay[part, None])
        place = at[part, None].long() + torch.arange(size)
        inside = place < audio.shape[1]
        for channel, share in enumerate((torch.cos(side[part]), torch.sin(side[part]))):
            audio[channel].index_add_(0, place[inside], (body * (gain[part] * share)[:, None])[inside])


def _curve(samples: int, per_second: float, rate: int, chance: torch.Generator) -> Tensor:
    """Smooth random curve [T] from 0 to 1 with a new target `per_second` times a second."""
    points = torch.rand(1, 1, math.ceil(samples * per_second / rate) + 2, generator=chance)
    return torch.nn.functional.interpolate(points, size=samples, mode="linear", align_corners=True)[0, 0]


def _hiss(samples: int, centre: float, octaves: float, rate: int, chance: torch.Generator) -> Tensor:
    """[2, T] of steady noise around `centre` Hz."""
    frames = samples // _HOP + 2
    hertz = torch.linspace(0, rate / 2, 129).clamp_min(40)
    gains = torch.exp(-((hertz / centre).log2() / octaves).square())
    return filtered_noise(white_noise(2, frames * _HOP, chance), gains.expand(2, frames, -1))[0][:, :samples]


def _sides(count: int, width: float, chance: torch.Generator) -> Tensor:
    return math.pi / 4 * (1 + _uniform(count, -width, width, chance))


def _arc(audio: Tensor, buzz: float, dense: float, bright: float, rate: int, chance: torch.Generator, dying: bool) -> None:
    """Discharges that follow the mains hum but miss, stagger and now and then snap."""
    samples = audio.shape[1]
    count = int(samples / rate * buzz * 1.2) + 4
    at = (rate / buzz * (1 + 0.25 * torch.randn(count, generator=chance)).clamp_min(0.2)).cumsum(0)
    at = at[at < samples - 1]
    lit = _curve(samples, 9, rate, chance)[at.long()]
    if dying:
        lit = lit * torch.exp(-3 * at / samples) + 0.5 * torch.exp(-9 * at / samples)
    at, lit = at[lit > 0.62 - 0.35 * dense], lit[lit > 0.62 - 0.35 * dense]
    gain = 0.35 * lit * torch.exp(0.7 * torch.randn(len(at), generator=chance))
    _add_clicks(audio, at, gain, _uniform(len(at), 0.0004, 0.0022, chance), bright * _uniform(len(at), 0.6, 2.2, chance),
                0.6, _sides(len(at), 0.35, chance), rate, chance)
    snaps = int(torch.poisson(torch.tensor(samples / rate * (2 + 6 * dense)), generator=chance))
    at = samples * torch.rand(snaps, generator=chance) ** (2.5 if dying else 1)
    _add_clicks(audio, at.clamp_max(samples - 1), _uniform(snaps, 0.4, 1.0, chance), _uniform(snaps, 0.003, 0.014, chance),
                bright * _uniform(snaps, 0.3, 1.2, chance), 0.8, _sides(snaps, 0.6, chance), rate, chance)


def _faults(samples: int, colour: float, dense: float, rate: int, chance: torch.Generator) -> Tensor:
    """Pieces of 12 to 110 ms: silence, held numbers, square tones, and the piece before stuck in a loop."""
    audio = torch.zeros(2, samples)
    begin, before = 0, None
    while begin < samples:
        size = min(samples - begin, int(rate * 0.012 * 9 ** float(torch.rand(1, generator=chance))))
        kind, pick = torch.rand(2, generator=chance).tolist()
        time = torch.arange(size)
        if kind < 0.42 - 0.25 * dense:
            piece = torch.zeros(size)
        elif before is not None and kind < 0.62:
            piece = before[time % max(32, int(len(before) * (0.1 + 0.3 * pick)))]
        elif kind < 0.82:  # noise read too slowly
            hold = max(2, int(rate / (colour * 900 * 12**pick)))
            piece = (2 * torch.rand(size // hold + 1, generator=chance) - 1)[time // hold]
        else:
            piece = torch.sign(torch.sin(2 * math.pi * colour * 110 * 24**pick / rate * time) + 1e-6)
        before = piece if kind >= 0.42 - 0.25 * dense and size > 64 else before
        piece = (piece * 7).round() / 7 * 0.5  # four bits
        left = 0.3 + 0.7 * float(torch.rand(1, generator=chance))
        audio[0, begin : begin + size] = piece * left
        audio[1, begin : begin + size] = piece * (1.3 - left)
        begin += size
    return audio


def texture(name: str, pitch: float, samples: int, velocity: float, rate: int, seed: int = 0) -> Tensor:
    """[2, samples] of one of TEXTURES."""
    chance = torch.Generator().manual_seed(seed)
    colour, dense, length = 2 ** ((pitch - 60) / 12), velocity / 127, samples / rate
    if name == "glitch":
        audio = _faults(samples, colour, dense, rate, chance)
    elif name in ("spark", "zap"):
        audio = torch.zeros(2, samples)
        _arc(audio, 100 * colour**0.5, dense, 3200 * colour**0.5, rate, chance, name == "zap")
        if name == "zap":  # the first strike falls in pitch
            time = torch.arange(min(samples, round(0.35 * rate))) / rate
            fall = colour * (90 + 2600 * torch.exp(-time / 0.035))
            strike = torch.tanh(3 * torch.sin(2 * math.pi * wrapped_cumsum(fall / rate) + 2.5 * torch.randn(len(time), generator=chance)
                                               * torch.exp(-time / 0.06)))
            audio[:, : len(time)] += 0.8 * strike * torch.exp(-time / 0.07)
    else:
        vinyl = name == "vinyl"
        if vinyl:  # soft surface noise and the rumble of the motor
            audio = 0.05 * _hiss(samples, 3000 * colour, 1.6, rate, chance) + 0.25 * _hiss(samples, 60, 0.7, rate, chance)
        else:
            swell = _curve(samples, 7, rate, chance)
            torn = (_curve(samples, 23, rate, chance) > 0.3 - 0.2 * dense).float()
            torn = torch.nn.functional.avg_pool1d(torn[None, None], 65, 1, 32)[0, 0]
            audio = _hiss(samples, 1900 * colour, 0.9, rate, chance) * (0.25 + 0.75 * swell) * (0.15 + 0.85 * torn)
            whistle = colour * (500 + 1900 * _curve(samples, 1.3, rate, chance))  # a station that is nearly found
            audio += 0.1 * _curve(samples, 2, rate, chance) ** 2 * torch.sin(2 * math.pi * wrapped_cumsum(whistle / rate))
        for per_second, loud, longest in ((14, 0.1, 0.0008), (1.6, 0.6, 0.003)) if vinyl else ((45, 0.5, 0.002),):
            count = int(torch.poisson(torch.tensor(length * per_second * (0.4 + 1.2 * dense)), generator=chance))
            gain = (loud * 0.35 * _uniform(count, 0.05, 1, chance) ** -0.7).clamp_max(1.0)  # few are strong
            _add_clicks(audio, _uniform(count, 0, samples - 1, chance), gain, _uniform(count, 0.0002, longest, chance),
                        colour * _uniform(count, 900, 4500, chance), 0.35, _sides(count, 0.8, chance), rate, chance)
    audio = torch.tanh(2 * audio) / 2  # single clicks would use up the headroom of the whole song
    edge = min(samples // 2, round(0.004 * rate))
    audio[:, :edge] *= torch.linspace(0, 1, edge)
    audio[:, samples - edge :] *= torch.linspace(1, 0, edge)
    return audio
