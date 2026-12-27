"""Short strings and percussion of VSCO 2 Community Edition (CC0)."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.wav import read_pcm
from lnae.datasets.analysis import analyse_note
from lnae.datasets.provenance import Provenance
from lnae.datasets.recorded import MAX_DETUNE_CENTS
from lnae.datasets.synthetic import midi_to_hz
from lnae.datasets.wideband import NEVER, WIDEBAND, _entry, _level, _pad, _save, even_out

SOURCE = "VSCO 2 Community Edition, Versilian Studios / Sam Gossner, Simon Dalzell"
NAME = re.compile(r"_([A-G]#?)(-?\d)_v(\d)_rr(\d)", re.IGNORECASE)
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SOFT, LOUD = 60, 115  # velocities given to the lower and the upper layer


def label(name: str) -> tuple[int, int, int] | None:
    """(MIDI pitch, layer, take) from a file name. These folders write C3 for the C that is MIDI 60."""
    found = NAME.search(name)
    if not found:
        return None
    step, octave, layer, take = found.groups()
    return 12 * (int(octave) + 2) + STEPS[step[0].upper()] + ("#" in step), int(layer), int(take)


def prepare_short(root: Path, sources: dict[str, list[int]], out: Path, device: str, seconds: float = 1.5) -> list[str]:
    """One instrument from several string sections. `sources` maps a folder to its [lowest, highest] pitch.

    The sections were recorded at different levels, so the notes of a section and layer are moved together
    until their median level fits the velocity; differences between notes stay. First takes are for training,
    second takes for validation: the same pitches, but other strokes.
    """
    synth, notes, rejected = WIDEBAND, [], []
    for folder, (low, high) in sources.items():
        groups: dict[int, list[dict]] = {}
        files = [(label(p.name), p) for p in sorted((root / folder).glob("*.wav"))]
        top = max(name[1] for name, _ in files if name)
        for name, path in files:
            if name is None or not low <= name[0] <= high:
                continue
            pitch, layer, take = name
            audio, rate = read_pcm(path)
            if rate != synth.sample_rate:
                raise ValueError(f"{path.name}: {rate} Hz")
            level = _level(audio, synth)
            start = max(0, int((level > level.max() - 30).nonzero()[0]) - 2)
            audio = audio[start * synth.hop :][: round(seconds * rate)]
            edge = min(len(audio), rate // 10)
            audio[-edge:] *= torch.linspace(1, 0, edge)
            audio = _pad(audio, synth, seconds)
            nominal = float(midi_to_hz(torch.tensor(float(pitch))))
            result = analyse_note(audio.to(device), nominal, synth)
            cents = float(1200 * torch.log2(torch.tensor(result.f0 / nominal)))
            if not abs(cents) <= MAX_DETUNE_CENTS:
                rejected.append(f"{path.name}: {cents:+.0f} cents from its label")
                continue
            velocity = LOUD if layer == top else SOFT
            groups.setdefault(velocity, []).append(_entry(
                audio, result, file=f"{folder}/{path.name}", pitch=pitch, velocity=velocity, duration=NEVER,
                cents=cents, split="train" if take == 1 else "val"))
        for velocity, group in groups.items():
            loud = torch.stack([n["audio"][: rate // 4].square().mean().sqrt() for n in group]).median()
            gain = float(0.1 * (velocity / 127) ** 2 / loud)
            for note in group:
                for key in ("audio", "harmonics", "noise"):
                    note[key] = note[key] * gain
            notes += group
    even_out(notes)
    _save(notes, out, Provenance("vsco2/" + "+".join(sources), SOURCE, "CC0 1.0", True))
    return rejected


BANDS = torch.logspace(torch.log10(torch.tensor(40.0)), torch.log10(torch.tensor(20000.0)), 25)
TIMES = torch.tensor([0, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4])


def band_levels(audio: Tensor, rate: int) -> Tensor:
    """Mean power [bands, times] around the instants TIMES; windows grow with time."""
    spectrum = torch.fft.rfft(audio.double())
    frequency = torch.fft.rfftfreq(len(audio), 1 / rate)
    levels = torch.zeros(len(BANDS) - 1, len(TIMES))
    for b, (low, high) in enumerate(zip(BANDS[:-1], BANDS[1:])):
        band = torch.fft.irfft(spectrum * ((frequency >= low) & (frequency < high)), len(audio))
        total = torch.nn.functional.pad(band.square().cumsum(0), (1, 0))
        for t, at in enumerate(TIMES.tolist()):
            half = max(0.0015, 0.25 * at)
            a, z = (min(max(round(x * rate), 0), len(audio)) for x in (at - half, at + half))
            if z > a:
                levels[b, t] = (total[z] - total[a]) / (z - a)
    return levels


def find_modes(audio: Tensor, rate: int, count: int = 24, top: float = 2500.0) -> list[list[float]]:
    """[frequency, amplitude, seconds to fall by 60 dB] of the strongest ringing partials, loudest first."""
    begin = round(0.03 * rate)  # after the stroke itself
    part = audio[begin : begin + round(1.0 * rate)].double()
    size = 2**18
    window = torch.hann_window(len(part), dtype=torch.float64)
    spectrum = torch.fft.rfft(part * window, size).abs()
    last = min(round(top / rate * size), len(spectrum) - 2)
    inner = spectrum[1:last]
    peaks = ((inner > spectrum[: last - 1]) & (inner >= spectrum[2 : last + 1])).nonzero()[:, 0] + 1
    peaks = peaks[spectrum[peaks].argsort(descending=True)]
    modes: list[list[float]] = []
    time = torch.arange(len(audio), dtype=torch.float64) / rate
    width = round(0.06 * rate)
    kernel = torch.hann_window(width, dtype=torch.float64)
    for peak in peaks.tolist():
        frequency = peak * rate / size
        if len(modes) >= count or spectrum[peak] < 0.003 * spectrum[peaks[0]]:
            break
        if frequency < 25 or any(abs(frequency - m[0]) < 6 for m in modes):
            continue
        # The partial alone, followed over time: a straight line through its level in dB.
        turned = audio.double() * torch.polar(torch.ones_like(time), -2 * torch.pi * frequency * time)
        frames = turned[: round(2.0 * rate)].unfold(0, width, width // 4)
        level = 20 * torch.log10((frames * kernel).sum(1).abs() * 2 / kernel.sum() + 1e-9)
        at = (torch.arange(len(level)) * (width // 4) + width / 2) / rate
        use = (at > 0.04) & (level > level.max() - 35)
        use &= torch.cumprod(torch.cat([torch.ones(2), (use[2:] | (at[2:] < 0.06)).float()]), 0) > 0
        if use.sum() < 4:
            continue
        x, y = at[use], level[use]
        slope = float(((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum())
        seconds = min(max(-60 / min(slope, -2.0), 0.05), 30.0)
        # Carried back to the stroke, but a short partial must not grow beyond what was heard.
        amplitude = 10 ** (min(float(y.mean() - slope * x.mean()), float(y.max()) + 6) / 20)
        modes.append([round(frequency, 2), float(f"{amplitude:.4g}"), round(seconds, 3)])
    return modes


def analyse_hit(audio: Tensor, rate: int, count: int = 24) -> dict:
    """A hit as ringing partials plus noise: what the partials leave unexplained in each band over time."""
    loud = audio.abs()
    start = max(0, int((loud > 0.05 * loud.max()).nonzero()[0]) - round(0.001 * rate))
    audio = audio[start:]
    audio = audio / audio.abs().max()
    modes = find_modes(audio, rate, count)
    time = torch.arange(len(audio), dtype=torch.float64) / rate
    ringing = sum((a * torch.sin(2 * torch.pi * f * time) * torch.exp(-6.9 * time / s) for f, a, s in modes),
                  torch.zeros_like(time))
    left = (band_levels(audio, rate) - band_levels(ringing, rate)).clamp_min(0).sqrt()
    return {"modes": modes, "noise": [[float(f"{x:.3g}") for x in band] for band in left.tolist()]}
