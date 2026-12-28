"""Play one score twice: with the trained instruments, and with the recordings they were trained on.

The recordings are played as a plain sampler plays them: nearest pitch and dynamic, resampled to the written pitch,
cut at the note-off, crossfaded in slurs. Notes, timing, places, reverb and drums are the same in both versions, and
every part is set to the loudness it has with the trained instruments. Needs data/wideband (not in Git).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.wav import write_wav
from lnae.composition.score import KIT, TIMPANI
from lnae.composition.studio import SAMPLE_RATE, Studio
from lnae.datasets.wideband import NEVER, track_pitch
from lnae.dsp import Mixer, master
from lnae.performance.midi import MidiNote
from lnae.performance.performer import Performer, Style, _ease

TAPS = 32
FADE = 0.2  # seconds in which a released note falls by 60 dB


def read_at(audio: Tensor, start: float, step: float, count: int) -> Tensor:
    """`count` samples from position `start`, `step` apart, through a windowed sinc. Silence outside."""
    at = start + step * torch.arange(count, dtype=torch.float64)
    left = at.floor().long()
    offset = torch.arange(TAPS) - TAPS // 2 + 1
    away = (at - left).float()[:, None] - offset
    cutoff = min(1.0, 1 / step)
    weight = cutoff * torch.sinc(cutoff * away) * torch.cos(math.pi * away / (TAPS + 1)).square()
    index = left[:, None] + offset
    inside = (index >= 0) & (index < len(audio))
    return (audio[index.clamp(0, len(audio) - 1)] * inside * weight).sum(1).float()


class Sampler(Performer):
    """A performer that plays recordings. Phrases and players come from `Performer`."""

    def __init__(self, base: Performer, recordings: Path) -> None:
        self.__dict__.update(base.__dict__)
        self.notes = [{key: note[key] for key in ("audio", "pitch", "velocity", "cents", "duration")}
                      for note in torch.load(recordings, weights_only=True)["notes"]]
        for note in self.notes:
            loud = note["audio"].abs()
            note["onset"] = int((loud > 0.1 * loud.max()).nonzero()[0])
        self.last: dict | None = None
        self.shifts: list[float] = []

    def _choose(self, note: MidiNote, chance: torch.Generator) -> dict:
        layer = min({n["velocity"] for n in self.notes if abs(n["pitch"] - note.pitch) <= 4},
                    key=lambda v: abs(v - note.velocity))
        near = sorted((n for n in self.notes if n["velocity"] == layer), key=lambda n: abs(n["pitch"] - note.pitch))
        closest = abs(near[0]["pitch"] - note.pitch)
        near = [n for n in near if abs(n["pitch"] - note.pitch) <= closest + (len(near) > 1 and closest == 0)]
        exact = [n for n in near if abs(n["pitch"] - note.pitch) == closest]
        # Never the same recording twice running: another take, else the recording a semitone away.
        free = [n for n in exact if n is not self.last] or [n for n in near if n is not self.last] or near
        self.last = free[int(torch.randint(len(free), (1,), generator=chance))]
        if self.last["duration"] < NEVER:
            self._tune(self.last)
        return self.last

    def _tune(self, sample: dict) -> None:
        """Songs use the first second of a held note, which can be 10 cents away from the mean of all of it."""
        nominal = 440 * 2 ** ((sample["pitch"] - 69) / 12)
        heard = sample["audio"][: round(1.5 * self.synth.sample_rate)].to(self.device)
        track, sure = track_pitch(heard, self.synth, nominal / 1.19, nominal * 1.19)
        steady = track[self.rate // 5 :][sure[self.rate // 5 :] > 0.8]
        if len(steady):
            sample["cents"] = float(1200 * torch.log2(steady.median() / nominal))
        sample["duration"] = NEVER  # done

    def play(self, notes: list[MidiNote], style: Style = Style(), seed: int = 0) -> Tensor:
        chance = torch.Generator().manual_seed(seed)
        rate = self.synth.sample_rate
        starts = [round((n.start - notes[0].start) * rate) for n in notes]
        off = starts[-1] + max(1, round(notes[-1].duration * rate))
        total = off + round(FADE * rate)
        audio = torch.zeros(total)
        for i, (note, start) in enumerate(zip(notes, starts)):
            sample = self._choose(note, chance)
            cents = 100 * (note.pitch - sample["pitch"]) - sample["cents"] + style.detune
            step = 2 ** (cents / 1200)
            self.shifts.append(abs(note.pitch - sample["pitch"]))
            glide = round(max(style.glide, 0.03) * rate)
            until = min(total, starts[i + 1] + glide) if i + 1 < len(notes) else total
            inside = sample["onset"] + self.SKIP * rate if i else max(0, sample["onset"] - 0.03 * rate)
            piece = read_at(sample["audio"], inside, step, until - start)
            piece *= (note.velocity / 127) ** self.dynamics * 10 ** (0.025 * style.vary * float(torch.randn(1, generator=chance)))
            when = torch.arange(len(piece))
            if i:
                piece *= torch.sin(math.pi / 2 * _ease(when / glide))
            else:
                piece *= (when / (0.003 * rate)).clamp_max(1)
            if i + 1 < len(notes):
                piece *= torch.cos(math.pi / 2 * _ease((when - (starts[i + 1] - start)) / glide))
            audio[start:until] += piece
        fall = torch.arange(total - off) / (total - off)
        audio[off:] *= 10 ** (-3 * fall) * (1 - fall)
        return audio


class SampledStudio(Studio):
    def instrument(self, name: str) -> list[Performer]:
        if name not in self._loaded:
            path = self.root / "data" / "wideband" / f"{name}.pt"
            self._loaded[name] = [Sampler(super().instrument(name)[0], path)]
        return self._loaded[name]


def level(audio: Tensor) -> float:
    """RMS in dB of the half seconds that are not nearly silent."""
    power = audio.reshape(-1, audio.shape[-1]).square().sum(0).unfold(0, SAMPLE_RATE // 2, SAMPLE_RATE // 2).mean(1)
    return float(10 * power[power > 1e-3 * power.max()].mean().log10())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/compare"))
    parser.add_argument("--clip", type=float, nargs=2, default=(0, 32), help="seconds of the song in the alternating file")
    parser.add_argument("--turn", type=float, default=8.0, help="seconds of each version in turn")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    studios = {"lnae": Studio(root), "samples": SampledStudio(root)}
    score, _ = studios["lnae"]._review(args.score.read_text(encoding="utf-8"))
    missing = {p.instrument for p in score.parts.values()} - {KIT, TIMPANI}
    missing = {n for n in missing if not (root / "data" / "wideband" / f"{n}.pt").exists()}
    if missing:
        sys.exit(f"No recordings prepared for {sorted(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    levels: dict[str, float] = {}
    songs = {}
    for version, studio in studios.items():
        began = time.perf_counter()
        mixer = Mixer(SAMPLE_RATE, score.room, round(score.seconds * SAMPLE_RATE))
        for part, channel in studio._channels(score):
            here = level(channel.audio)
            if version == "lnae":
                levels[part] = here
            else:
                print(f"  {part}: recordings {here - levels[part]:+.1f} dB, evened out")
                channel = replace(channel, audio=channel.audio * 10 ** ((levels[part] - here) / 20))
            mixer.add(channel)
        songs[version] = master(mixer.result(), SAMPLE_RATE)[0]
        path = args.out / f"{args.score.stem}-{version}.wav"
        write_wav(path, songs[version], SAMPLE_RATE)
        print(f"{path}: {time.perf_counter() - began:.0f} s")
    for name, people in studios["samples"]._loaded.items():
        shifts = torch.tensor(people[0].shifts, dtype=torch.float32)
        print(f"  {name}: moved by {shifts.mean():.1f} semitones on average, {shifts.max():.0f} at most")
    first, last = args.clip
    turns, silence = [], torch.zeros(2, SAMPLE_RATE // 2)
    at = first
    while at < last:
        for version in songs:
            piece = songs[version][:, round(at * SAMPLE_RATE) : round((at + args.turn) * SAMPLE_RATE)].clone()
            ramp = (torch.arange(piece.shape[1]) / (0.02 * SAMPLE_RATE)).clamp_max(1)
            turns += [piece * ramp * ramp.flip(0), silence]
        at += args.turn
    write_wav(args.out / f"{args.score.stem}-alternating.wav", torch.cat(turns, 1), SAMPLE_RATE)


if __name__ == "__main__":
    main()
