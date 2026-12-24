"""Play notes of any length, pitch and velocity on a trained instrument."""

from __future__ import annotations

import torch
from torch import Tensor

from lnae.datasets.synthetic import NoteSegment, midi_to_hz
from lnae.dsp import DRUMS, SynthParams, SynthState, drum_hit, synthesize, white_noise
from lnae.dsp.mixing import pan
from lnae.models.instrument import HarmonicNoiseInstrument
from lnae.performance.midi import MidiNote

BLOCK_FRAMES = 1000  # 4 s at 250 Hz, so long notes need no more memory than short ones


def _mix(sounds: list[tuple[int, Tensor]]) -> Tensor:
    """Add sounds, [T] or [2, T], that start at the given samples."""
    length = max((start + audio.shape[-1] for start, audio in sounds), default=0)
    mix = torch.zeros(*(sounds[0][1].shape[:-1] if sounds else ()), length)
    for start, audio in sounds:
        mix[..., start : start + audio.shape[-1]] += audio
    return mix


class Performer:
    """Turns the one note length an instrument was trained on into any length.

    The network is only asked about notes held for `held` seconds. A shorter note follows that
    note until its own note-off and then fades the way the trained note fades; a longer one
    keeps the sound it had at `held`, or keeps dying away if the instrument `decays`. Outside the trained pitches or velocities, the nearest
    trained tone is played at the requested pitch.
    """

    def __init__(
        self, model: HarmonicNoiseInstrument, held: float = 3.0, softest: float = 25.0,
        dynamics: float = 0.0, decays: bool = False,
    ) -> None:
        """`dynamics` adds loudness (velocity / 127) ** dynamics, for instruments whose
        recordings change tone but not level with velocity. 2 is the usual MIDI curve."""
        self.model, self.synth = model, model.synth
        self.softest, self.dynamics, self.decays = softest, dynamics, decays
        self.device = next(model.parameters()).device
        self.held = round(held * self.synth.control_rate)
        self.release = round(model.config.max_release * self.synth.control_rate)
        self._learned: dict[tuple[float, float], tuple[Tensor, Tensor]] = {}

    def _learned_note(self, pitch: float, velocity: float) -> tuple[Tensor, Tensor]:
        """Levels [F, K] and [F, M] of the note as trained, envelope included."""
        if (pitch, velocity) not in self._learned:
            low, high = self.model.config.pitch_range
            frames = self.held + self.release + 1
            segment = NoteSegment(
                torch.tensor([min(max(pitch, low), high)]),
                torch.tensor([min(max(velocity, self.softest), 127.0)]),
                torch.tensor([self.held / self.synth.control_rate]), torch.tensor([0]), frames,
                midi_to_hz(torch.tensor([[float(pitch)]])).expand(1, frames),
            ).to(self.device)
            with torch.no_grad():
                params = self.model.predict(segment)
            gain = params.envelope[0].unsqueeze(-1)
            self._learned[pitch, velocity] = params.harmonics[0] * gain, params.noise[0] * gain
        return self._learned[pitch, velocity]

    def parameters(self, pitch: float, velocity: float, duration: float) -> SynthParams:
        """Synthesis parameters of one note, release included."""
        off = max(1, round(duration * self.synth.control_rate))
        count = torch.arange(off + 1, device=self.device)
        frames = count.clamp_max(self.held)
        learned = self._learned_note(pitch, velocity)
        longer = torch.ones(off + 1, 1, device=self.device)
        if self.decays and off > self.held:  # continue the mean slope of the last trained second
            second = self.synth.control_rate
            before, last = (learned[0][at].norm().clamp_min(1e-9) for at in (self.held - second, self.held))
            slope = ((last / before).log() / second).clamp_max(0)
            longer = (slope * (count - self.held).clamp_min(0)).exp()[:, None]

        def reshape(levels: Tensor) -> Tensor:
            fade = levels[self.held + 1 :] / levels[self.held].clamp_min(1e-9)
            body = levels[frames] * longer
            return torch.cat([body, body[-1] * fade.clamp_max(1)])[None]

        harmonics, noise = (reshape(x) for x in learned)
        f0 = midi_to_hz(torch.tensor([[float(pitch)]], device=self.device)).expand(harmonics.shape[:2])
        loudness = (velocity / 127) ** self.dynamics
        return SynthParams(f0, harmonics, torch.full_like(f0, loudness), noise)

    def play(self, pitch: float, velocity: float, duration: float, seed: int = 0) -> Tensor:
        """One note as [T] samples on the CPU."""
        params = self.parameters(pitch, velocity, duration)
        generator = torch.Generator().manual_seed(seed)
        state: SynthState | None = None
        blocks = []
        for at in range(0, params.f0.shape[1] - 1, BLOCK_FRAMES):
            cut = slice(at, at + BLOCK_FRAMES + 1)  # neighbouring blocks share a frame
            part = SynthParams(params.f0[:, cut], params.harmonics[:, cut],
                               params.envelope[:, cut], params.noise[:, cut])
            noise = white_noise(1, (part.f0.shape[1] - 1) * self.synth.hop, generator, self.device)
            audio, state = synthesize(part, noise, self.synth, state)
            blocks.append(audio[0].cpu())
        return torch.cat(blocks)

    def perform(self, notes: list[MidiNote], first_seed: int = 0) -> Tensor:
        """Mix all notes into [T] samples. Each note has its own noise; nothing is normalised."""
        rate = self.synth.sample_rate
        return _mix([(round(n.start * rate), self.play(n.pitch, n.velocity, n.duration, first_seed + i))
                     for i, n in enumerate(notes)])


class DrumKit:
    """Plays General MIDI drum notes with `lnae.dsp.drums`. Durations are ignored."""

    # Drums the kit does not have -> the nearest one it has.
    NEAREST = {35: 36, 40: 38, 44: 42, 41: 45, 43: 45, 48: 50, 52: 49, 53: 51, 55: 49, 57: 49, 59: 51,
               54: 42, 69: 70, 82: 70}

    # Places as heard from the audience; everything else is in the centre.
    PLACES = {DRUMS["hat"]: 0.35, DRUMS["openhat"]: 0.35, DRUMS["shaker"]: 0.5, DRUMS["ride"]: -0.4,
              DRUMS["crash"]: -0.5, DRUMS["hightom"]: 0.3, DRUMS["midtom"]: -0.1, DRUMS["lowtom"]: -0.45,
              DRUMS["rim"]: 0.15}

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate

    def perform(self, notes: list[MidiNote], first_seed: int = 0) -> Tensor:
        """Mix all hits into stereo [2, T] samples; unknown drums are silent."""
        hits = []
        ordered = sorted(notes, key=lambda n: n.start)
        for index, note in enumerate(ordered):
            drum = self.NEAREST.get(note.pitch, note.pitch)
            if drum not in DRUMS.values():
                continue
            audio = drum_hit(drum, note.velocity, self.sample_rate, first_seed + index)
            if drum == DRUMS["openhat"]:  # the next closed hat stops it
                close = next((n.start for n in ordered[index + 1 :] if n.start > note.start
                              and self.NEAREST.get(n.pitch, n.pitch) == DRUMS["hat"]), None)
                if close is not None:
                    since = torch.arange(len(audio)) / self.sample_rate - (close - note.start)
                    audio = audio * (1 - since / 0.01).clamp(0, 1)
            hits.append((round(note.start * self.sample_rate), pan(audio, self.PLACES.get(drum, 0.0))))
        return _mix(hits) if hits else torch.zeros(2, 0)
