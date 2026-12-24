"""Synthesised drums: tuned decays plus shaped noise. Nothing here is learned or recorded."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lnae.dsp.noise import white_noise
from lnae.dsp.oscillator import sine_oscillator

# Names used in scores -> General MIDI drum notes.
DRUMS = {"kick": 36, "rim": 37, "snare": 38, "clap": 39, "lowtom": 45, "midtom": 47, "hightom": 50,
         "hat": 42, "openhat": 46, "crash": 49, "ride": 51, "shaker": 70}
# Inharmonic partials of a cymbal in Hz; those above Nyquist are dropped.
_METAL = (2113.0, 2737.0, 3391.0, 4127.0, 4723.0, 5419.0, 6203.0, 6871.0, 7529.0, 8311.0, 9203.0)


def _decay(time: Tensor, seconds: float) -> Tensor:
    """Falls by 60 dB in `seconds`."""
    return torch.exp(-6.9 * time / seconds)


def _band(noise: Tensor, low: float, high: float, rate: int) -> Tensor:
    """Noise with smooth, about one-third-octave wide, edges at `low` and `high`."""
    frequency = torch.fft.rfftfreq(len(noise), 1 / rate).clamp_min(1.0)
    gain = torch.sigmoid(12 * torch.log2(frequency / low)) * torch.sigmoid(12 * torch.log2(high / frequency))
    return torch.fft.irfft(torch.fft.rfft(noise) * gain, len(noise))


def _tone(time: Tensor, start: float, end: float, sweep: float, rate: int) -> Tensor:
    """A sine gliding from `start` to `end` Hz with time constant `sweep` seconds."""
    frequency = end + (start - end) * torch.exp(-time / sweep)
    return sine_oscillator(frequency[None], 1.0, rate)[0][0]


def drum_hit(note: int, velocity: float, rate: int, seed: int = 0) -> Tensor:
    """One hit [T]. Harder hits are louder (velocity squared) and have more attack."""
    if note not in DRUMS.values():
        raise ValueError(f"no drum for MIDI note {note}")
    v = velocity / 127
    name = next(k for k, number in DRUMS.items() if number == note)
    seconds = {"kick": 0.5, "rim": 0.12, "snare": 0.35, "clap": 0.35, "hat": 0.12, "openhat": 0.7,
               "crash": 2.2, "ride": 1.4, "shaker": 0.12}.get(name, 0.6)
    time = torch.arange(round(seconds * rate)) / rate
    noise = white_noise(1, len(time), torch.Generator().manual_seed(seed))[0]
    top = 0.48 * rate
    if name == "kick":
        body = _tone(time, 170 + 60 * v, 50, 0.025, rate) * _decay(time, 0.42)
        audio = 0.9 * body + 0.35 * v * _band(noise, 1500, 6000, rate) * _decay(time, 0.03)
    elif name == "snare":
        shell = 0.45 * _tone(time, 240, 185, 0.02, rate) + 0.25 * _tone(time, 380, 330, 0.02, rate)
        wires = _band(noise, 900, top, rate)
        audio = shell * _decay(time, 0.16) + wires * (0.55 * _decay(time, 0.26) + 0.3 * v * _decay(time, 0.05))
    elif name == "rim":
        audio = (0.5 * _tone(time, 1700, 1650, 0.01, rate) + 0.4 * _band(noise, 1200, 5000, rate)) * _decay(time, 0.06)
    elif name == "clap":
        bursts = sum(_decay((time - at).clamp_min(0), length) * (time >= at)
                     for at, length in ((0.0, 0.02), (0.011, 0.02), (0.022, 0.24)))
        audio = 0.9 * _band(noise, 900, 4500, rate) * bursts
    elif name == "shaker":
        audio = 0.5 * _band(noise, 4500, top, rate) * _decay(time, 0.1) * (time / 0.012).clamp_max(1)
    elif name.endswith("tom"):
        pitch = {"lowtom": 95, "midtom": 130, "hightom": 175}[name]
        audio = (0.8 * _tone(time, 1.6 * pitch, pitch, 0.04, rate) * _decay(time, 0.5)
                 + 0.2 * v * _band(noise, 800, 5000, rate) * _decay(time, 0.04))
    else:
        partials = [f for f in _METAL if f < top]
        phases = torch.rand(len(partials), generator=torch.Generator().manual_seed(note))
        metal = sum(torch.sin(2 * math.pi * (f * time + p)) for f, p in zip(partials, phases)) / len(partials)
        length, low, ring = {"hat": (0.07, 5000, 0.5), "openhat": (0.6, 4500, 0.6),
                             "crash": (2.1, 2200, 0.35), "ride": (1.3, 3500, 0.9)}[name]
        audio = 0.45 * (_band(noise, low, top, rate) + ring * metal) * _decay(time, length)
        audio = audio + 0.25 * v * _band(noise, 3000, top, rate) * _decay(time, 0.03)
    edge = round(0.002 * rate)  # end without a click
    audio[-edge:] *= torch.linspace(1, 0, edge)
    return audio * v**2
