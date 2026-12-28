"""Singers computed from the shape of a throat. No recording and no training.

A source by rule (the pulses of the vocal folds) passes through the resonances of a measured vocal tract. The shapes in
`throats.json` come from MRI scans of twelve male singers (CC0; `scripts/measure_throats.py`): the cross-section every
fortieth of the way from the vocal folds to the teeth, for the vowels a, o and u. What the scans do not give was set by
hand: the lips, the broad balance of the spectrum, and women, who are the same throats made smaller.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

from lnae.datasets.provenance import Provenance
from lnae.datasets.synthetic import NoteSegment
from lnae.dsp import SynthConfig, SynthParams

PROVENANCE = Provenance("vocal tract shapes of 12 singers", "MRI of the vocal tract, Mainka et al. 2015, doi:10.5061/dryad.r22h4",
                        "CC0 1.0", True)
STEP = 5.0  # Hz between the points of a resonance curve
GRID = np.arange(0, 22051, STEP)
GRID[0] = 1.0
DENSITY, SPEED = 1.14e-3, 35000.0  # of warm air, in g/cm3 and cm/s
LIPS = {"a": (0.8, 5.0), "o": (1.2, 1.1), "u": (1.5, 0.45)}  # length (cm) and opening (cm2): the scans end at the teeth
WOMEN = (0.86, 0.83)  # size against a man, altos and sopranos in turn
# dB added at these frequencies of a man: first toward the median spectrum published with the scans, then, for o and u,
# into the valleys, which are shallower in real voices than plane waves make them.
PLACES = (0, 900, 1500, 2100, 2700, 3300, 3900, 4600, 6000, 22050)
BALANCE = np.array([0, 0, 5, 6, 9, 8, 0, -5, -6, -10])
VALLEYS = {"men": (0, 0, 8, 9, 9, 7, 4, 1, 5, 6), "women": (0, 8, 16, 12, 3, -6, -2, 1, 5, 6)}


@lru_cache(1)
def throats() -> dict[str, list[dict]]:
    """By vowel, for every singer: `length` (cm) and `area` (cm2) from the vocal folds to the teeth."""
    return json.loads((Path(__file__).parent / "throats.json").read_text(encoding="utf-8"))


def resonance(area: list[float], length: float, vowel: str, size: float = 1.0) -> np.ndarray:
    """|flow at the lips / flow at the vocal folds| on GRID.

    Plane waves through a chain of short tubes. The walls yield, the air loses energy along them, and the lips radiate.
    """
    lip, opening = LIPS[vowel]
    shape = np.maximum(np.array(area, float), 0.15)
    count = len(shape) - 1
    larynx = round(1.8 / length * count) + 1
    shape[:larynx] = np.minimum(shape[:larynx], 1.3)  # in some scans this narrow tube merges with its neighbours
    areas = np.r_[(shape[1:] + shape[:-1]) / 2, min(shape[-1], opening)] * size**2
    lengths = np.r_[np.full(count, length / count), lip] * size
    w = 2 * np.pi * GRID
    chain = np.eye(2, dtype=complex)[:, :, None] * np.ones_like(w)
    for a, l in zip(areas, lengths):
        around = 2 * np.sqrt(np.pi * a) * 1.2
        friction = around / a**2 * np.sqrt(w * DENSITY * 1.86e-4 / 2)
        heat = around * 0.4 / (DENSITY * SPEED**2) * np.sqrt(5.5e-5 * w / (2 * 0.24 * DENSITY))
        z = friction + 1j * w * DENSITY / a
        y = heat + 1j * w * a / (DENSITY * SPEED**2) + around / (1600 + 1.5j * w)
        turn, impedance = np.sqrt(z * y), np.sqrt(z / y)
        c, s = np.cosh(turn * l), np.sinh(turn * l)
        chain = np.einsum("ijf,jkf->ikf", chain, np.array([[c, impedance * s], [s / impedance, c]]))
    end = areas[-1]
    resistance = 128 * DENSITY * SPEED / (9 * np.pi**2) / end
    inertia = 1j * w * 8 * DENSITY * np.sqrt(end / np.pi) / (3 * np.pi) / end
    return 1 / np.abs(chain[1, 0] * inertia * resistance / (resistance + inertia) + chain[1, 1])


def formants(curve: np.ndarray) -> np.ndarray:
    """The frequencies (Hz) at which a resonance curve peaks."""
    inside = curve[1:-1]
    return GRID[1:-1][(inside > curve[:-2]) & (inside >= curve[2:])]


class VocalTract(nn.Module):
    """One singer on one vowel. Predicts control-rate parameters like a trained instrument."""

    synth = SynthConfig(44100, 252, 128, 65)

    def __init__(self, vowel: str, women: bool, index: int) -> None:
        super().__init__()
        chance = np.random.default_rng(index)
        throat = throats()[vowel][index]
        self.vowel, self.size = vowel, WOMEN[index % 2] if women else 1.0
        curve = resonance(throat["area"], throat["length"], vowel, self.size * (1 + 0.02 * chance.standard_normal()))
        level = 20 * np.log10(curve)
        top = 5500  # Hz; plane waves are no longer true above about 5 kHz
        level = np.where(GRID > top, np.interp(GRID, [top, 22050], [np.median(level[900:1100]), 0]), level)
        level = level + np.interp(GRID * self.size, PLACES, BALANCE * (0.7 if women else 1.0))
        if vowel != "a":
            level = level + np.interp(GRID * self.size, PLACES, VALLEYS["women" if women else "men"])
        self.level = nn.Parameter(torch.tensor(level, dtype=torch.float32), requires_grad=False)
        self.first = float(formants(curve)[0])
        self.bright = 1 + 0.15 * float(chance.standard_normal())
        self.middle = 440.0 if women else 165.0  # Hz, a note of average loudness
        self.config = SimpleNamespace(pitch_range=(55, 84) if women else (40, 69), max_release=0.5, n_extra=0)

    def at(self, hz: Tensor, f0: Tensor | None = None) -> Tensor:
        """dB by which the throat passes the frequencies `hz` of a note at `f0`."""
        if f0 is not None and self.vowel != "a":
            # Singers open the mouth on high notes, so that the first resonance never lies below the note.
            f0, top = f0.clamp_min(self.first), 2200 / self.size
            between = self.first + (hz - f0) * (top - self.first) / (top - f0)
            hz = torch.where(hz <= f0, hz * self.first / f0, torch.where(hz < top, between, hz))
        place = (hz / STEP).clamp(0, len(self.level) - 2)
        left = place.long()
        return torch.lerp(self.level[left], self.level[left + 1], place - left)

    def _loudness(self, f0: Tensor) -> Tensor:
        number = torch.arange(1, self.synth.n_harmonics + 1.0, device=f0.device)
        level = self.at(number * f0, f0) - 20 * number.log10() - 10 * (1 + (number * f0 / 2600) ** 2).log10()
        return 10 * (10 ** (level / 10)).sum().log10()

    def predict(self, notes: NoteSegment) -> SynthParams:
        """Parameters of one note [1, F, ...]."""
        f0 = notes.f0()
        pitch, time = f0[0, :, None], torch.arange(f0.shape[1], device=f0.device) / self.synth.control_rate
        off, force = notes.gate[0], float(notes.velocity[0]) / 127
        hz = pitch * torch.arange(1, self.synth.n_harmonics + 1, device=f0.device)
        # The folds close more firmly, which is brighter, once a note has set in, and when it is louder.
        firm = (time / 0.18).clamp(0, 1) * (1 - (time - off).clamp_min(0) / 0.25).clamp(0, 1)
        edge = (700 + 3300 * force**1.3 * self.bright) / self.size * (0.45 + 0.55 * firm)[:, None]
        source = -20 * (hz / pitch).log10() - 10 * (1 + (hz / edge) ** 2).log10()
        # Singers even out most of what the resonances do to the loudness of a note.
        even = 0.6 * (self._loudness(f0.new_tensor(self.middle)) - self._loudness(f0[0, 0]))
        rise = 1 - torch.exp(-((torch.minimum(time, off) / 0.07) ** 1.5))
        envelope = (rise * torch.exp(-(time - off).clamp_min(0) / 0.09))[:, None]
        harmonics = 10 ** ((source + self.at(hz, pitch) - 26 + even) / 20) * (hz < self.synth.sample_rate / 2)
        bands = torch.linspace(0, self.synth.sample_rate / 2, self.synth.n_noise_bands, device=f0.device)
        breath = 10 ** ((self.at(bands) - 47 - 8 * (bands.clamp_min(2500) / 2500).log2()) / 20) * (0.6 + 0.4 * force)
        return SynthParams(f0, (harmonics * envelope)[None], torch.ones_like(f0), (breath * envelope)[None])
