"""Play notes of any length, pitch and velocity on a trained instrument."""

from __future__ import annotations

import torch
from torch import Tensor

from lnae.datasets.synthetic import NoteSegment, midi_to_hz
from lnae.dsp import SynthParams, SynthState, synthesize, white_noise
from lnae.models.instrument import HarmonicNoiseInstrument
from lnae.performance.midi import MidiNote

BLOCK_FRAMES = 1000  # 4 s at 250 Hz, so long notes need no more memory than short ones


def song_level(mix: Tensor, gain: float) -> tuple[Tensor, float]:
    """Apply one gain to a whole song, lowered if it would clip, and return the gain used."""
    peak = float(mix.abs().max()) if len(mix) else 0.0
    gain = min(gain, 0.98 / peak) if peak > 0 else gain
    return mix * gain, gain


class Performer:
    """Turns the one note length an instrument was trained on into any length.

    The network is only asked about notes held for `held` seconds. A shorter note follows that
    note until its own note-off and then fades the way the trained note fades; a longer one
    keeps the sound it had at `held`. Outside the trained pitches or velocities, the nearest
    trained tone is played at the requested pitch.
    """

    def __init__(
        self, model: HarmonicNoiseInstrument, held: float = 3.0, softest: float = 25.0,
        dynamics: float = 0.0,
    ) -> None:
        """`dynamics` adds loudness (velocity / 127) ** dynamics, for instruments whose
        recordings change tone but not level with velocity. 2 is the usual MIDI curve."""
        self.model, self.synth = model, model.synth
        self.softest, self.dynamics = softest, dynamics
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
        frames = torch.arange(off + 1, device=self.device).clamp_max(self.held)

        def reshape(levels: Tensor) -> Tensor:
            fade = levels[self.held + 1 :] / levels[self.held].clamp_min(1e-9)
            body = levels[frames]
            return torch.cat([body, body[-1] * fade.clamp_max(1)])[None]

        harmonics, noise = (reshape(x) for x in self._learned_note(pitch, velocity))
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
        mix = torch.zeros(0)
        for index, note in enumerate(notes):
            audio = self.play(note.pitch, note.velocity, note.duration, seed=first_seed + index)
            start = round(note.start * rate)
            if start + len(audio) > len(mix):
                mix = torch.nn.functional.pad(mix, (0, start + len(audio) - len(mix) + 10 * rate))
            mix[start : start + len(audio)] += audio
        end = max((round(n.start * rate) + (max(1, round(n.duration * self.synth.control_rate))
                   + self.release) * self.synth.hop for n in notes), default=0)
        return mix[:end]
