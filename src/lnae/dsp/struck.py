"""Pianos, harps, plucked basses, bars and short bow strokes: partials that ring and die away by themselves, plus the noise of the stroke.

Computed from the parameters that `scripts/model_struck.py` measures (see `lnae.datasets.modes`); no recording is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from lnae.dsp.noise import white_noise

_BLOCK = 512
SOFT_START = 0.002  # s
_PIECE = 128  # blocks computed at once


@dataclass
class Struck:
    """An instrument. N recorded notes, their partials one after another."""

    pitch: Tensor  # [N] MIDI
    velocity: Tensor  # [N]
    cents: Tensor  # [N] how far the recorded note was from its pitch
    seconds: Tensor  # [N] until the note cannot be heard
    first: Tensor  # [N + 1] index of the first partial of every note
    partials: Tensor  # [K, 6] Hz, decay per second, then real and imaginary part left and right
    noise: Tensor  # [N, 2, bands, times] mean level
    onset: Tensor  # [N, bands, times] gain of the partials, which rise after the stroke
    level: Tensor  # [N, bands] dB, the loudness of every note in the first half second
    edges: Tensor
    times: Tensor
    low: float
    high: float
    provenance: dict
    near: float = 0.0  # semitones within which strokes of other pitches also serve, so that repeated notes differ


@cache
def load_struck(path: Path) -> Struck:
    return Struck(**torch.load(path, weights_only=True))


def steps(position: Tensor, axis: Tensor, values: Tensor) -> Tensor:
    """Straight lines between `values` [..., n] at `axis` [n], constant outside."""
    right = torch.searchsorted(axis, position).clamp(1, len(axis) - 1)
    share = ((position - axis[right - 1]) / (axis[right] - axis[right - 1])).clamp(0, 1)
    return torch.lerp(values[..., right - 1], values[..., right], share)


def middles(times: Tensor) -> Tensor:
    """Where the measured intervals lie on the logarithmic time axis of `log(t + 0.002)`."""
    borders = torch.cat([times, 2 * times[-1:]])
    return ((borders[1:] + borders[:-1]) / 2 + 0.002).log()


def _weights(seconds: Tensor, times: Tensor) -> Tensor:
    """[len(times), T]: `values @ weights` is `steps` at these seconds."""
    return steps((seconds.float() + 0.002).log(), middles(times), torch.eye(len(times)))


@cache
def _first_weights(rate: int, times: tuple[float, ...]) -> Tensor:
    return _weights(torch.arange(_PIECE * _BLOCK) / rate, torch.tensor(times))


def band_of(hertz: Tensor, edges: Tensor) -> Tensor:
    return (torch.searchsorted(edges, hertz.contiguous(), right=True) - 1).clamp(0, len(edges) - 2)


def choose(model: Struck, pitch: float, velocity: float, take: int = 0) -> tuple[int, Tensor]:
    """The recorded note to play (`take` picks one of several alike), and the change in dB per band that turns its loudness and colour into those of `velocity`.

    Between two recorded strengths the colour is interpolated; beyond them it follows (velocity)^2 and gets darker or brighter.
    """
    near = model.pitch[(model.pitch - pitch).abs().argmin()]
    speeds = model.velocity[model.pitch == near].unique()
    layers = [((model.pitch == near) & (model.velocity == speed)).nonzero()[:, 0] for speed in speeds]
    chosen = int((speeds - velocity).abs().argmin())
    takes = layers[chosen]
    if model.near:
        takes = (((model.pitch - pitch).abs() <= max(model.near, float((near - pitch).abs()))) & (model.velocity == speeds[chosen])).nonzero()[:, 0]
    note = int(takes[take % len(takes)])
    levels = torch.stack([model.level[layer].mean(0) for layer in layers], 1)
    wanted = steps(torch.tensor(float(velocity)), speeds, levels) if len(layers) > 1 else levels[:, 0]
    beyond = 40 * math.log10(max(velocity, 1) / float(torch.tensor(float(velocity)).clamp(speeds[0], speeds[-1])))
    middle = (model.edges[1:] * model.edges[:-1]).sqrt().log2()
    change = (wanted - model.level[note]).clamp(-18, 18) + beyond * (1 + 0.06 * (middle - math.log2(500)).clamp(-2, 4))
    return note, change


def struck_note(model: Struck, pitch: float, velocity: float, seconds: float, rate: int, seed: int = 0,
                damping: float = 0.0, mute: float = 0.0) -> Tensor:
    """[2, T]. After `seconds` the damper falls: the sound then dies by 60 dB in `damping` seconds (0: it never falls).
    `mute` from 0 to 1 is the edge of the hand on the strings: everything dies sooner, high partials first."""
    chance = torch.Generator().manual_seed(seed)
    note, change = choose(model, pitch, velocity, int(torch.randint(1000, (1,), generator=chance)))
    # Real pianos are tuned a little wide, so only what exceeds 10 cents is put right.
    cents = float(model.cents[note])
    ratio = 2 ** ((pitch - float(model.pitch[note])) / 12 - (cents - max(-10.0, min(10.0, cents))) / 1200)
    table = model.partials[int(model.first[note]) : int(model.first[note + 1])]
    table = table[table[:, 0] * ratio < 0.45 * rate]
    length = float(model.seconds[note])
    if damping:
        length = min(length, seconds + 1.2 * damping)
    samples = round(length * rate)
    middle = (model.edges[1:] * model.edges[:-1]).sqrt().log2()
    gain = 10 ** ((steps(table[:, 0].clamp_min(20).log2(), middle, change) + 0.4 * torch.randn(len(table), generator=chance)) / 20)
    fall = table[:, 1].double() + mute * (7 + 0.012 * table[:, 0].double().clamp_max(4000))
    s = torch.complex(-fall, 2 * math.pi * ratio * table[:, 0].double())
    fine = torch.exp(s[:, None] * torch.arange(_BLOCK, dtype=torch.float64) / rate).to(torch.complex64)
    audio = torch.zeros(2, samples)
    level = torch.complex(table[:, [2, 4]], table[:, [3, 5]]).T * gain  # [2, K]
    band = band_of(table[:, 0], model.edges)  # the partials of a band rise together
    rise = model.onset[note]
    for start in range(0, samples, _PIECE * _BLOCK):
        begin = torch.arange(start, min(start + _PIECE * _BLOCK, samples), _BLOCK, dtype=torch.float64) / rate
        coarse = torch.exp(begin[:, None] * s)
        size = min(_PIECE * _BLOCK, samples - start)
        if start:  # by now the curves are nearly flat, so one value per block will do
            groups = [(slice(None), None)]
            coarse = coarse * (rise @ _weights(begin + 0.5 * _BLOCK / rate, model.times)).T[:, band]
        else:
            curves = rise @ _first_weights(rate, tuple(model.times.tolist()))
            groups = [((band == i).nonzero()[:, 0], curves[i, :size]) for i in band.unique().tolist()]
        for chosen, curve in groups:
            now = (coarse[:, chosen] * level[:, None, chosen]).to(torch.complex64)
            piece = (now.real @ fine[chosen].real - now.imag @ fine[chosen].imag).reshape(2, -1)[:, :size]
            audio[:, start : start + size] += piece if curve is None else piece * curve
    audio += _stroke(model, note, change, samples, rate, chance)
    if model.near:  # players of a section never start in the same instant; an abrupt start would click
        fade = min(samples, round(SOFT_START * rate))
        audio[:, :fade] *= torch.sin(torch.linspace(0, math.pi / 2, fade)).square()
    if damping and samples > round(seconds * rate):
        begin = round(seconds * rate)
        time = torch.arange(samples - begin) / rate
        audio[:, begin:] *= 10 ** (-3 * time / damping)
    edge = min(samples, round(0.03 * rate))
    audio[:, -edge:] *= torch.linspace(1, 0, edge)
    return audio


@cache
def _noise_bank(rate: int, edges: tuple[float, ...], length: int) -> Tensor:
    """[bands, 2, length + 1 s] of noise with a power of 1 in every band; about 30 MB, shared by all notes."""
    length += rate
    spectrum = torch.fft.rfft(white_noise(2, length, torch.Generator().manual_seed(0))) * 3**0.5  # uniform noise has a power of 1/3
    hertz = torch.fft.rfftfreq(length, 1 / rate)
    bank = torch.zeros(len(edges) - 1, 2, length)
    for i, (low, high) in enumerate(zip(edges, edges[1:])):
        inside = (hertz >= low) & (hertz < high)
        if inside.any():
            bank[i] = torch.fft.irfft(spectrum * inside, length) / float(inside.float().mean()) ** 0.5
    return bank


def _stroke(model: Struck, note: int, change: Tensor, samples: int, rate: int, chance: torch.Generator) -> Tensor:
    """The noise of the hammer or finger, and of the body it shakes."""
    result = torch.zeros(2, samples)
    length = min(samples, round(2 * float(model.times[-1]) * rate))
    bank = _noise_bank(rate, tuple(model.edges.tolist()), round(2 * float(model.times[-1]) * rate))
    late = int(torch.randint(bank.shape[2] - length + 1, (1,), generator=chance))  # another stretch for every note
    signs = 2 * torch.randint(2, (len(bank),), generator=chance) - 1
    weights = _weights(torch.arange(length) / rate, model.times)
    levels = model.noise[note].clamp_min(1e-9).log()
    for i, low in enumerate(model.edges[:-1].tolist()):
        if low > 0.45 * rate or float(model.noise[note, :, i].max()) < 1e-7:
            continue
        result[:, :length] += signs[i] * bank[i, :, late : late + length] * (levels[:, i] @ weights).exp() * 10 ** (float(change[i]) / 20)
    result[:, : round(0.0005 * rate)] *= torch.linspace(0, 1, round(0.0005 * rate))
    return result
