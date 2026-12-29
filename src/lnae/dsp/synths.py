"""Synthesisers, computed: nothing here is learned or recorded.

A tone is read from a table of one period. The table is drawn anew for every control frame with the
filter already applied to its harmonics, so filter sweeps cost little and nothing folds back at Nyquist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from lnae.dsp.noise import filtered_noise, white_noise
from lnae.dsp.oscillator import wrapped_cumsum
from lnae.dsp.textures import TEXTURES, texture

HOP = 256  # samples between control frames
_FRAMES = 128  # frames drawn at once


@dataclass(frozen=True)
class Patch:
    """Settings of one synthesiser. Times are in seconds."""

    wave: str = "saw"  # saw, square, pulse (25%), sine, warm (sine with a few harmonics), keys, bell, or noise: rise, fall, swell, texture
    voices: int = 1
    detune: float = 0.0  # cents of the outermost voices
    width: float = 0.0  # 0: all voices in the centre, 1: across the whole stereo picture
    attack: float = 0.003
    decay: float = 0.3  # until the sound has covered 63% of the way to `sustain`
    sustain: float = 1.0
    release: float = 0.08
    cutoff: float = 16000.0  # Hz of the low-pass when it rests, for C4; moves with the pitch by `track`
    track: float = 0.5
    sweep: float = 0.0  # octaves by which the filter starts higher
    sweep_time: float = 0.15
    resonance: float = 0.8
    sub: float = 0.0  # level of a sine one octave lower
    drop: float = 0.0  # semitones by which the pitch starts higher
    drop_time: float = 0.03
    drive: float = 0.0
    free: bool = True  # voices start anywhere in their period; False: always alike, which keeps basses even
    low: int = 24
    high: int = 108


PATCHES = {
    "supersaw": Patch(voices=7, detune=19, width=0.9, decay=0.5, sustain=0.8, release=0.18, cutoff=9000, sweep=0.6, low=36),
    "sawlead": Patch(voices=3, detune=7, width=0.35, decay=0.4, sustain=0.8, release=0.1, cutoff=6500, sweep=0.8, resonance=1.0, low=48),
    "chiplead": Patch("pulse", decay=0.2, sustain=0.75, release=0.04, low=48),
    "synthpluck": Patch(voices=5, detune=10, width=0.7, decay=0.22, sustain=0.0, release=0.2, cutoff=900, sweep=3.2, sweep_time=0.07, resonance=1.3, low=36),
    "synthpad": Patch(voices=5, detune=13, width=1.0, attack=0.5, decay=1.0, sustain=0.9, release=0.9, cutoff=2200, resonance=0.7, low=36, high=96),
    "subbass": Patch("warm", attack=0.006, release=0.05, sustain=0.95, free=False, low=24, high=60),
    "reese": Patch(voices=4, detune=24, width=0.3, release=0.06, cutoff=900, track=0.3, resonance=1.1, sub=0.7, drive=0.5, low=24, high=64),
    "sawbass": Patch(voices=2, detune=6, decay=0.25, sustain=0.6, release=0.05, cutoff=900, sweep=2.2, sweep_time=0.09, resonance=1.4, sub=0.6, drive=0.3, free=False, low=24, high=67),
    "bass808": Patch("warm", decay=0.9, sustain=0.0, release=0.12, drop=12, drop_time=0.025, drive=0.6, free=False, low=24, high=60),
    "synthkeys": Patch("keys", decay=1.3, sustain=0.0, release=0.2, width=0.3, voices=2, detune=3, free=False, low=36, high=96),
    "synthbell": Patch("bell", decay=1.1, sustain=0.0, release=0.5, width=0.5, voices=2, detune=3, free=False, low=60, high=108),
    "riser": Patch("rise", low=36, high=96),
    "faller": Patch("fall", low=36, high=96),
    "cymbalswell": Patch("swell", low=36, high=96),
    **{name: Patch("texture", low=36, high=96) for name in TEXTURES},
}


def _shape(wave: str, count: int) -> Tensor:
    """Amplitudes of the harmonics 1 to `count`."""
    k = torch.arange(1, count + 1, dtype=torch.float32)
    if wave == "saw":
        return 0.6 / k
    if wave in ("square", "pulse"):
        return 0.9 / k * torch.sin(math.pi * k * (0.25 if wave == "pulse" else 0.5))
    if wave == "warm":
        return torch.where(k == 1, 1.0, torch.where(k <= 4, 0.25 / k**1.5, 0.0))
    return (k == 1).float()


def _low_pass(ratio: Tensor, resonance: float) -> Tensor:
    """Gain of a filter that falls by 24 dB per octave; `ratio` is frequency over cutoff."""
    square = ratio.square()
    return 1 / (((1 - square).square() + square / resonance**2) * (1 + square.square())).sqrt()


def _table_tone(patch: Patch, f0: Tensor, cutoff: Tensor, turns: list[tuple[float, float]], rate: int) -> list[Tensor]:
    """One wave [T] per voice for the frames `f0` and `cutoff` [F + 1]; `turns` holds pitch ratio and first phase."""
    highest = 0.46 * rate / max(ratio for ratio, _ in turns)
    count = min(1024, max(1, int(highest / float(f0.min()))))
    size = min(4096, max(512, 2 ** math.ceil(math.log2(4 * count))))
    k, shape = torch.arange(1, count + 1), _shape(patch.wave, count)
    samples = (len(f0) - 1) * HOP
    place = torch.arange(HOP).repeat(_FRAMES) / HOP
    waves = [torch.empty(samples) for _ in turns]
    start = [phase for _, phase in turns]
    for first in range(0, len(f0) - 1, _FRAMES):
        part = slice(first, first + _FRAMES + 1)
        partials = f0[part, None] * k
        gains = shape * _low_pass(partials / cutoff[part, None], patch.resonance) * ((highest - partials) / 800).clamp(0, 1)
        spectrum = torch.zeros(len(partials), size // 2 + 1, dtype=torch.complex64)
        spectrum[:, 1 : count + 1] = torch.complex(torch.zeros_like(gains), -0.5 * size * gains)
        tables = torch.fft.irfft(spectrum, size).flatten()
        frames = len(partials) - 1
        rows, blend = torch.arange(frames).repeat_interleave(HOP) * size, place[: frames * HOP]
        frequency = torch.lerp(f0[part][rows // size], f0[part][rows // size + 1], blend)
        for i, (ratio, _) in enumerate(turns):
            ends = wrapped_cumsum(frequency * (ratio / rate)) + start[i]
            phase = torch.cat([torch.tensor([start[i]]), ends[:-1]]) % 1
            start[i] = float(ends[-1]) % 1
            at = phase * size
            left = at.long().clamp_max(size - 1)
            mix, right = at - left, (left + 1) % size
            now = torch.lerp(tables[rows + left], tables[rows + right], mix)
            later = torch.lerp(tables[rows + size + left], tables[rows + size + right], mix)
            waves[i][first * HOP : (first + frames) * HOP] = torch.lerp(now, later, blend)
    return waves


def _struck_tone(patch: Patch, f0: Tensor, turns: list[tuple[float, float]], rate: int, v: float) -> list[Tensor]:
    """Frequency modulation: `keys` is an electric piano with a tine, `bell` has partials that are not harmonic."""
    frequency = torch.nn.functional.interpolate(f0[None, None], size=(len(f0) - 1) * HOP + 1, mode="linear", align_corners=True)[0, 0, :-1]
    time = torch.arange(len(frequency)) / rate
    top = float(f0.max())
    waves = []
    for ratio, first in turns:
        def turn(multiple: float) -> Tensor:
            return 2 * math.pi * (wrapped_cumsum(frequency * (ratio * multiple / rate)) + first * multiple)

        if patch.wave == "keys":
            tine = 0.7 * v * min(1.0, 0.2 * rate / (15 * top)) * torch.exp(-time / 0.12)
            body = (0.25 + 1.1 * v) * torch.exp(-time / 0.7)
            wave = 0.75 * torch.sin(turn(1) + body * torch.sin(turn(1))) + 0.3 * torch.sin(turn(1) + tine * torch.sin(turn(14)))
        else:
            index = (0.6 + 1.6 * v) * min(1.0, 0.2 * rate / (5 * top))
            wave = 0.6 * torch.sin(turn(1) + index * torch.exp(-time / 0.35) * torch.sin(turn(3.5)))
            if 4.1 * top < 0.45 * rate:
                wave = wave + 0.2 * torch.exp(-time / 0.25) * torch.sin(turn(4.07))
        waves.append(wave)
    return waves


def _noise_tone(patch: Patch, pitch: float, samples: int, rate: int, seed: int) -> Tensor:
    """[2, T] of moving noise that lasts exactly as long as the note: a riser, a faller or a cymbal swell."""
    frames = max(2, math.ceil(samples / 512))
    noise = white_noise(2, frames * 512, torch.Generator().manual_seed(seed))
    place = torch.linspace(0, 1, frames)
    if patch.wave == "fall":
        place = 1 - place
    hertz = torch.linspace(0, rate / 2, 129)
    if patch.wave == "swell":
        gains = torch.sigmoid((hertz - 2500) / 500) * (0.15 + 0.85 * place[:, None] ** 2)
        level = 0.001 ** (1 - place)
    else:
        centre = 300 * (30 ** place[:, None])
        gains = torch.exp(-((hertz.clamp_min(50) / centre).log2() / 0.9).square())
        level = (0.05 + 0.95 * place) * place.clamp_min(0.02) ** 0.5
    audio = filtered_noise(noise, (gains * level[:, None]).expand(2, -1, -1))[0][:, :samples]
    if patch.wave != "swell":  # a tone climbs into the written pitch from an octave below
        path = torch.linspace(-12, 0, samples)
        if patch.wave == "fall":
            path = path.flip(0)
        phase = wrapped_cumsum(440 * 2 ** ((pitch - 69 + path) / 12) / rate)
        tone = sum(torch.sin(2 * math.pi * k * phase) / k for k in range(1, 7))
        audio = 0.8 * audio + 0.12 * tone * torch.nn.functional.interpolate(level[None, None], size=samples, mode="linear")[0]
    edge = min(samples // 2, round(0.004 * rate))
    audio[:, :edge] *= torch.linspace(0, 1, edge)
    audio[:, samples - edge :] *= torch.linspace(1, 0, edge)
    return audio


def synth_tone(name: str, pitches: list[tuple[float, float]], seconds: float, velocity: float, rate: int, seed: int = 0,
               glide: float = 0.05, vibrato: float = 0.0) -> Tensor:
    """One sound [2, T] that is held for `seconds` and then released.

    `pitches` holds (second, pitch) and starts at 0; later entries are reached by a glide without a new attack.
    """
    patch, v = PATCHES[name], velocity / 127
    if patch.wave == "texture":
        return texture(name, pitches[0][1], max(1024, round(seconds * rate)), velocity, rate, seed) * v**1.5
    if patch.wave in ("rise", "fall", "swell"):
        return _noise_tone(patch, pitches[0][1], max(1024, round(seconds * rate)), rate, seed) * v**1.5
    whole = seconds + 5 * patch.release
    if patch.sustain == 0:  # it has died away by then, however long the note is
        whole = min(whole, patch.attack + 7 * patch.decay)
    frames = math.ceil(whole * rate / HOP)
    time = torch.arange(frames + 1) * HOP / rate
    pitch = torch.full_like(time, pitches[0][1])
    begun = 0.0
    for at, target in pitches[1:]:
        pitch = pitch + (target - pitch) * ((time - at) / max(glide, 1e-3)).clamp(0, 1)
        begun = at
    if patch.drop:
        pitch = pitch + patch.drop * torch.exp(-time / patch.drop_time)
    if vibrato:
        depth = ((time - begun - 0.25) / 0.3).clamp(0, 1) * (seconds - begun > 0.4)
        pitch = pitch + vibrato / 100 * depth * torch.sin(2 * math.pi * 5.6 * time)
    f0 = 440 * 2 ** ((pitch - 69) / 12)

    chance = torch.Generator().manual_seed(seed)
    places = torch.linspace(-1, 1, patch.voices).tolist() if patch.voices > 1 else [0.0]
    first = torch.rand(patch.voices, generator=chance).tolist() if patch.free else [0.0] * patch.voices
    turns = [(2 ** (patch.detune * place / 1200), phase) for place, phase in zip(places, first)]
    if patch.wave in ("keys", "bell"):
        waves = _struck_tone(patch, f0, turns, rate, v)
    else:
        since = time.clone()
        for at, _ in pitches[1:]:
            since = torch.where(time >= at, time - at, since)
        opened = patch.sweep * torch.exp(-since / patch.sweep_time) + 1.6 * (v - 0.63)
        cutoff = patch.cutoff * 2 ** (opened + patch.track * (pitch - 60) / 12)
        waves = _table_tone(patch, f0, cutoff.clamp(40, 0.6 * rate), turns, rate)
    audio = torch.zeros(2, frames * HOP)
    for i, wave in enumerate(waves):
        side = patch.width * places[i] * (-1) ** (i // 2)  # neighbours in pitch stand on different sides
        angle = (side + 1) * math.pi / 4
        audio[0] += wave * (math.cos(angle) * (2 / patch.voices) ** 0.5)
        audio[1] += wave * (math.sin(angle) * (2 / patch.voices) ** 0.5)
    fine = torch.arange(frames * HOP) / rate
    if patch.sub:
        path = torch.nn.functional.interpolate(f0[None, None], size=len(fine) + 1, mode="linear", align_corners=True)[0, 0, :-1]
        audio += patch.sub * torch.sin(2 * math.pi * wrapped_cumsum(path / (2 * rate)))
    level = patch.sustain + (1 - patch.sustain) * torch.exp(-(fine - patch.attack).clamp_min(0) / patch.decay)
    level *= (fine / patch.attack).clamp_max(1) * torch.exp(-(fine - seconds).clamp_min(0) / patch.release)
    level *= ((fine[-1] - fine) / min(0.02, whole / 4)).clamp(0, 1)  # end without a click
    if patch.drive:
        push = 1 + 4 * patch.drive
        audio = torch.tanh(push * audio * level) / push**0.6
        return audio * v**1.5
    return audio * level * v**1.5
