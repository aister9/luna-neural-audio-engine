"""Percussion from measured parameters: ringing partials and shaped noise (`scripts/model_drums.py`)."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from lnae.dsp.noise import white_noise


@cache
def _models() -> dict:
    return json.loads((Path(__file__).parent / "drum_models.json").read_text(encoding="utf-8"))


def measured_names() -> tuple[str, ...]:
    return tuple(_models()["drums"])


def source() -> str:
    return _models()["source"]


def measured_hit(name: str, v: float, rate: int, seed: int, tune: float = 1.0) -> Tensor:
    """One hit [T] with a peak near 1. `v` from 0 to 1 picks the measured layer; chance picks the take.

    No hit equals another: partials vary by about 1.5 dB and 7% in length, and the noise is new.
    `tune` multiplies the frequencies of the partials.
    """
    model = _models()
    drum = model["drums"][name]
    chance = torch.Generator().manual_seed(seed + 7919)
    layers = drum["layers"]
    takes = layers[min(int(v * len(layers)), len(layers) - 1)]
    hit = takes[int(torch.randint(len(takes), (1,), generator=chance))]
    time = torch.arange(round(drum["seconds"] * rate)) / rate
    modes = torch.tensor([m for m in hit["modes"] if m[0] * tune < 0.45 * rate], dtype=torch.float64)
    audio = torch.zeros_like(time)
    if len(modes):
        vary = torch.randn(3, len(modes), generator=chance)
        gain = modes[:, 1] * 10 ** (1.5 * vary[0] / 20)
        fall = modes[:, 2] * (1 + 0.07 * vary[1]).clamp(0.7, 1.3)
        exact = time.double()
        for frequency, loud, seconds in zip(modes[:, 0].tolist(), gain.tolist(), fall.tolist()):
            wave = torch.sin(2 * math.pi * ((exact * frequency * tune) % 1)).float()
            audio += loud * wave * torch.exp(-6.9 * time / seconds)
        audio = audio * (time / 0.001).clamp_max(1)
    bands, times = torch.tensor(model["bands"]), torch.tensor(model["times"])
    spectrum = torch.fft.rfft(white_noise(1, len(time), torch.Generator().manual_seed(seed))[0])
    frequency = torch.fft.rfftfreq(len(time), 1 / rate)
    # Levels are straight lines between the measured instants, in dB over the logarithm of time.
    axis = (times + 0.002).log()
    at = (time + 0.002).log()
    right = torch.searchsorted(axis, at).clamp(1, len(axis) - 1)
    share = ((at - axis[right - 1]) / (axis[right] - axis[right - 1])).clamp(0, 1)
    for low, high, levels in zip(bands[:-1], bands[1:], hit["noise"]):
        inside = (frequency >= low) & (frequency < high)
        if low > 0.45 * rate or max(levels) < 1e-4 or not inside.any():
            continue
        band = torch.fft.irfft(spectrum * inside, len(time))
        log = torch.tensor(levels).clamp_min(1e-6).log()
        audio = audio + band / band.square().mean().sqrt() * torch.lerp(log[right - 1], log[right], share).exp()
    edge = round(0.15 * drum["seconds"] * rate)
    audio[-edge:] *= torch.linspace(1, 0, edge) ** 2
    return audio


def timpani_hit(pitch: float, velocity: float, rate: int, seed: int = 0) -> Tensor:
    """A kettledrum tuned to a MIDI pitch: the measured drum whose own note is nearest, retuned."""
    note = 440 * 2 ** ((pitch - 69) / 12)
    drums = {name: drum["pitch"] for name, drum in _models()["drums"].items() if "pitch" in drum}
    name = min(drums, key=lambda n: abs(math.log(drums[n] / note)))
    v = velocity / 127
    return 0.7 * v**2 * measured_hit(name, v, rate, seed, tune=note / drums[name])
