"""Synthesised drums: tuned decays plus shaped noise. Nothing here is learned or recorded."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lnae.dsp.measured import measured_hit
from lnae.dsp.noise import band_pass, white_noise
from lnae.dsp.oscillator import sine_oscillator, wrapped_cumsum

# Names used in scores -> General MIDI drum notes.
DRUMS = {"kick": 36, "rim": 37, "snare": 38, "clap": 39, "lowtom": 45, "midtom": 47, "hightom": 50,
         "hat": 42, "openhat": 46, "crash": 49, "ride": 51, "shaker": 70,
         "bassdrum": 20, "taiko": 21, "midtaiko": 22, "hightaiko": 23, "clang": 24,
         "gong": 25, "anvil": 26, "orchsnare": 27,
         "hardkick": 28, "impact": 29}  # the last seven are outside General MIDI
# Large drums: fundamental in Hz and seconds until it has fallen by 60 dB.
_SKINS = {"bassdrum": (44.0, 2.4), "taiko": (64.0, 1.7), "midtaiko": (92.0, 1.2), "hightaiko": (124.0, 0.9)}
# Modes of a circular membrane relative to the lowest, and the number of nodal diameters of each.
_MODES = ((1.0, 0), (1.594, 1), (2.136, 2), (2.296, 0), (2.653, 3), (2.918, 1), (3.156, 4), (3.501, 2), (3.6, 0),
          (4.06, 3), (4.154, 1))
# Inharmonic partials of a cymbal in Hz; those above Nyquist are dropped.
_METAL = (2113.0, 2737.0, 3391.0, 4127.0, 4723.0, 5419.0, 6203.0, 6871.0, 7529.0, 8311.0, 9203.0)


_MEASURED = {"bassdrum": 0.65, "crash": 0.5, "gong": 0.6, "anvil": 0.5, "orchsnare": 0.5}  # name: gain


def _decay(time: Tensor, seconds: float) -> Tensor:
    """Falls by 60 dB in `seconds`."""
    return torch.exp(-6.9 * time / seconds)


def _tone(time: Tensor, start: float, end: float, sweep: float, rate: int) -> Tensor:
    """A sine gliding from `start` to `end` Hz with time constant `sweep` seconds."""
    frequency = end + (start - end) * torch.exp(-time / sweep)
    return sine_oscillator(frequency[None], 1.0, rate)[0][0]


def _skin(time: Tensor, noise: Tensor, name: str, v: float, rate: int, chance: torch.Generator) -> Tensor:
    """A large drum. Where the stick lands changes from hit to hit, and with it the mix of modes."""
    low, seconds = _SKINS[name]
    spot, turn, tension, push = torch.rand(4, generator=chance).tolist()
    spot = 0.12 + 0.4 * spot  # distance from the centre: modes with nodal diameters need it
    low = low * (1 + 0.04 * (tension - 0.5))
    seconds = seconds * (0.5 + 0.5 * v) * (0.9 + 0.2 * push)  # soft hits die away sooner
    bend = 1 + (0.05 + 0.13 * v * v) * torch.exp(-time / 0.05)  # a hard hit stretches the skin
    cycles = (bend.double().cumsum(0) - bend[0]) * low / rate
    audio = torch.zeros_like(time)
    for ratio, diameters in _MODES:
        if low * ratio * 1.2 > 0.48 * rate:
            break
        level = (spot**diameters if diameters else 1 - 0.8 * spot) / ratio ** (1.5 - 0.7 * v)
        level *= 1 - 0.35 * abs(math.sin(math.pi * diameters * turn))
        audio += level * torch.sin(2 * math.pi * ((cycles * ratio) % 1)).float() * _decay(time, seconds / ratio**1.1)
    stick = band_pass(noise, 350, 3800, rate) * _decay(time, 0.05 + 0.03 * push)
    rattle = band_pass(noise, 60, 420, rate) * _decay(time, 0.3 * seconds)  # air and wood of the body
    rise = (time / (0.004 - 0.003 * v)).clamp_max(1)
    return (0.41 * audio + (0.09 + 0.55 * v * v) * stick + 0.23 * rattle) * rise


def _plate(time: Tensor, noise: Tensor, v: float, rate: int, chance: torch.Generator, tonal: bool) -> Tensor:
    """A metal plate: fixed modes, of which every hit excites others, and noise whose top dies first.

    `tonal` is a struck iron plate whose pitches are heard; otherwise a cymbal, mostly noise.
    """
    plate = torch.Generator().manual_seed(49)
    modes = 320 * (0.45 * rate / 320) ** torch.rand(90, generator=plate)
    gains = torch.randn(90, generator=chance) * (modes / 3000) ** (-0.35 + 0.3 * v)
    length = 2.6 * (1500 / modes).clamp(0.12, 1.3) ** 0.6 * (0.7 + 0.6 * torch.rand(90, generator=chance))
    phase = torch.rand(90, generator=chance)
    metal = torch.zeros_like(time)
    for f, g, s, p in zip(modes.tolist(), gains.tolist(), length.tolist(), phase.tolist()):
        metal += g * torch.sin(2 * math.pi * ((time.double() * f + p) % 1)).float() * _decay(time, s)
    hiss = torch.zeros_like(time)
    for low, high, s in ((900, 3000, 2.3), (3000, 7000, 1.9), (7000, 0.48 * rate, 1.1)):
        if low < 0.45 * rate:
            size = 0.8 + 0.4 * float(torch.rand(1, generator=chance))
            hiss += size * band_pass(noise, low, min(high, 0.48 * rate), rate) * _decay(time, s)
    bloom = 1 - (0.6 - 0.3 * v) * torch.exp(-time / 0.03)  # the plate needs a moment to fill
    return ((0.045 * metal + 0.2 * hiss) if tonal else (0.012 * metal + 0.36 * hiss)) * bloom


def _dance_hit(name: str, time: Tensor, noise: Tensor, v: float, rate: int) -> Tensor:
    """The dry, tight and bright hits of electronic music. Always alike except for their noise, so that the beat stays even."""
    top = 0.48 * rate

    def hiss(low: float, high: float, seconds: float) -> Tensor:
        return band_pass(noise, low, min(high, top), rate) * _decay(time, seconds)

    def swept(start: float, end: float, fast: float, slow: float) -> Tensor:
        """A sine that falls quickly at first, which is the punch, and then slowly."""
        path = end + (start - end) * (0.8 * torch.exp(-time / fast) + 0.2 * torch.exp(-time / slow))
        return torch.sin(2 * math.pi * wrapped_cumsum(path / rate))

    if name == "kick":
        body = swept(420, 47, 0.009, 0.045) * _decay(time, 0.4)
        return 0.95 * torch.tanh(1.8 * body) + 0.3 * hiss(2500, 9000, 0.012)
    if name == "hardkick":  # the long distorted tail of hardcore and artcore
        body = swept(700, 52, 0.010, 0.07) * _decay(time, 0.75)
        rough = torch.tanh(7 * body + 1.2 * body.square())
        return 0.8 * band_pass(rough, 38, 7000, rate) + 0.3 * hiss(2500, 10000, 0.012)
    if name == "snare":
        body = 0.7 * swept(420, 190, 0.012, 0.03) * _decay(time, 0.16)
        return torch.tanh(1.5 * (body + 0.75 * hiss(1200, 16000, 0.2) + 0.5 * hiss(3000, 12000, 0.03)))
    if name == "clap":
        bursts = sum(_decay((time - at).clamp_min(0), length) * (time >= at)
                     for at, length in ((0.0, 0.012), (0.009, 0.012), (0.019, 0.012), (0.029, 0.2)))
        return 1.3 * torch.tanh(1.4 * band_pass(noise, 1000, 9000, rate) * bursts)
    if name.endswith("tom"):
        pitch = {"lowtom": 80, "midtom": 115, "hightom": 160}[name]
        return torch.tanh(1.5 * swept(4 * pitch, pitch, 0.012, 0.08) * _decay(time, 0.4)) + 0.15 * hiss(1500, 8000, 0.03)
    if name == "impact":  # a boom with a long cloud, for the first beat of a section
        boom = torch.tanh(2 * swept(160, 34, 0.05, 0.25) * _decay(time, 2.0))
        return 0.8 * boom + 0.45 * hiss(150, 1500, 1.8) + 0.3 * hiss(1500, 9000, 1.0)
    metal = sum(torch.sign(torch.sin(2 * math.pi * f * time)) for f in (3205.0, 4530.0, 5665.0, 6470.0, 7990.0)) / 5
    length, low = {"hat": (0.055, 7500), "openhat": (0.34, 6500), "ride": (1.1, 5000)}[name]
    return band_pass(0.8 * noise + 0.35 * metal, low, top, rate) * _decay(time, length)


# Hits that the dance kit has of its own; it shares the others with the band's kit.
_DANCE = {"kick", "hardkick", "snare", "clap", "lowtom", "midtom", "hightom", "impact", "hat", "openhat", "ride"}


def drum_hit(note: int, velocity: float, rate: int, seed: int = 0, dance: bool = False) -> Tensor:
    """One hit [T]. Harder hits are louder (velocity squared) and have more attack."""
    if note not in DRUMS.values():
        raise ValueError(f"no drum for MIDI note {note}")
    v = velocity / 127
    name = next(k for k, number in DRUMS.items() if number == note)
    if name in _MEASURED:
        return _MEASURED[name] * v**2 * measured_hit(name, v, rate, seed)
    seconds = {"kick": 0.5, "rim": 0.12, "snare": 0.35, "clap": 0.35, "hat": 0.12, "openhat": 0.7,
               "crash": 2.8, "clang": 2.8, "ride": 1.4, "shaker": 0.12, "hardkick": 0.8, "impact": 2.6,
               **{drum: length for drum, (_, length) in _SKINS.items()}}.get(name, 0.6)
    time = torch.arange(round(seconds * rate)) / rate
    noise = white_noise(1, len(time), torch.Generator().manual_seed(seed))[0]
    top = 0.48 * rate
    chance = torch.Generator().manual_seed(seed + 7919)
    if name in ("hardkick", "impact") or (dance and name in _DANCE):
        audio = _dance_hit(name, time, noise, v, rate)
    elif name in _SKINS:
        audio = _skin(time, noise, name, v, rate, chance)
    elif name in ("crash", "clang"):
        audio = _plate(time, noise, v, rate, chance, tonal=name == "clang")
    elif name == "kick":
        body = _tone(time, 170 + 60 * v, 50, 0.025, rate) * _decay(time, 0.42)
        audio = 0.9 * body + 0.35 * v * band_pass(noise, 1500, 6000, rate) * _decay(time, 0.03)
    elif name == "snare":
        shell = 0.45 * _tone(time, 240, 185, 0.02, rate) + 0.25 * _tone(time, 380, 330, 0.02, rate)
        wires = band_pass(noise, 900, top, rate)
        audio = shell * _decay(time, 0.16) + wires * (0.55 * _decay(time, 0.26) + 0.3 * v * _decay(time, 0.05))
    elif name == "rim":
        audio = (0.5 * _tone(time, 1700, 1650, 0.01, rate) + 0.4 * band_pass(noise, 1200, 5000, rate)) * _decay(time, 0.06)
    elif name == "clap":
        bursts = sum(_decay((time - at).clamp_min(0), length) * (time >= at)
                     for at, length in ((0.0, 0.02), (0.011, 0.02), (0.022, 0.24)))
        audio = 0.9 * band_pass(noise, 900, 4500, rate) * bursts
    elif name == "shaker":
        audio = 0.5 * band_pass(noise, 4500, top, rate) * _decay(time, 0.1) * (time / 0.012).clamp_max(1)
    elif name.endswith("tom"):
        pitch = {"lowtom": 95, "midtom": 130, "hightom": 175}[name]
        audio = (0.8 * _tone(time, 1.6 * pitch, pitch, 0.04, rate) * _decay(time, 0.5)
                 + 0.2 * v * band_pass(noise, 800, 5000, rate) * _decay(time, 0.04))
    else:
        partials = [f for f in _METAL if f < top]
        phases = torch.rand(len(partials), generator=torch.Generator().manual_seed(note))
        metal = sum(torch.sin(2 * math.pi * (f * time + p)) for f, p in zip(partials, phases)) / len(partials)
        length, low, ring = {"hat": (0.07, 5000, 0.5), "openhat": (0.6, 4500, 0.6),
                             "ride": (1.3, 3500, 0.9)}[name]
        audio = 0.45 * (band_pass(noise, low, top, rate) + ring * metal) * _decay(time, length)
        audio = audio + 0.25 * v * band_pass(noise, 3000, top, rate) * _decay(time, 0.03)
    edge = round(0.002 * rate)  # end without a click
    audio[-edge:] *= torch.linspace(1, 0, edge)
    return audio * v**2
