"""Play notes of any length, pitch and velocity on a trained instrument."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from lnae.datasets.synthetic import NoteSegment, midi_to_hz
from lnae.dsp import DRUMS, SynthParams, SynthState, drum_hit, synthesize, white_noise
from lnae.dsp.mixing import pan
from lnae.dsp.oscillator import wrapped_cumsum
from lnae.models.instrument import HarmonicNoiseInstrument
from lnae.models.vocal_tract import VocalTract
from lnae.datasets.provenance import Provenance
from lnae.dsp.measured import timpani_hit
from lnae.dsp.struck import load_struck, struck_note
from lnae.dsp.synths import synth_tone
from lnae.performance.midi import MidiNote
from lnae.training.motion import wander

# Control frames synthesised at once. All harmonics of a block are held together, so this sets the peak memory of a note.
# A GPU mostly waits for its next command when blocks are short. 4 s keep songs below 500 MB; 8 s are no faster.
# A CPU gains nothing from longer blocks.
BLOCK_FRAMES = {"cuda": 1008, "cpu": 63}


class _Mix:
    """Adds sounds as they are made, so that only their sum is kept."""

    def __init__(self, sides: int, expected: int) -> None:
        self.audio, self.end = torch.zeros(sides, expected), 0

    def add(self, start: int, audio: Tensor, gain: Tensor | None = None) -> None:
        """Add [T] or [sides, T] at a sample; `gain` [sides] places a mono sound."""
        end = start + audio.shape[-1]
        if end > self.audio.shape[1]:
            self.audio = torch.nn.functional.pad(self.audio, (0, end - self.audio.shape[1]))
        self.audio[:, start:end] += audio if gain is None else gain[:, None] * audio
        self.end = max(self.end, end)

    def result(self) -> Tensor:
        return self.audio[:, : self.end]


@dataclass(frozen=True)
class Style:
    """What a player adds to the written notes. All zero plays every note exactly as learned."""

    legato: bool = False  # single notes that touch are joined in one breath or bow
    vibrato: float = 0.0  # cents to either side, on notes long enough to need it
    drift_cents: float = 0.0  # slow wandering of the pitch, standard deviation
    drift_db: float = 0.0  # and of the level; brightness follows it
    vary: float = 0.0  # 1: every note differs by about 0.5 dB in level, 0.7 dB per octave in tone, 1.5 cents
    detune: float = 0.0  # cents, constant
    speed: float = 1.0  # of the vibrato, relative to 5.3 cycles per second
    tilt: float = 0.0  # dB per octave: brighter above 0, darker below
    swell: float = 0.0  # dB by which a held note grows towards its middle
    bow: float = 0.0  # dB of extra noise while a note starts, also within a slur
    glide: float = 0.05  # seconds in which one slurred note turns into the next
    breath: float = 0.0  # seconds a singer lasts; in a choir everyone then breathes at another moment
    jitter: float = 0.0  # cents, standard deviation of the fast unsteadiness (4 to 20 Hz) of breath and bow
    alive: float = 0.0  # dB by which every partial wanders on its own
    motion: float = 0.0  # 1: partials wander, and follow the vibrato, as measured in the recordings; replaces alive and body
    body: float = 0.0  # dB per cent: how sharp the resonances are through which vibrato moves the partials
    scoop: float = 0.0  # cents by which the pitch typically misses when a phrase starts
    stroke: float = 0.0  # dB by which every partial differs from one note to the next, as between two real strokes
    quick: float = 0.0  # 1: soft notes start as fast as loud ones; recordings of single soft notes swell in slowly
    size: float = 1.0  # moves the resonances: 0.95 sounds like a slightly larger body or throat


def _ease(x: Tensor) -> Tensor:
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def _wander(frames: int, rate: int, generator: torch.Generator) -> Tensor:
    """Smooth random curve [F] of unit standard deviation that changes about three times a second."""
    points = torch.randn(1, 1, frames * 6 // rate + 4, generator=generator)
    curve = torch.nn.functional.interpolate(points, scale_factor=rate / 6, mode="linear", align_corners=True)
    kernel = torch.hann_window(rate // 3 | 1, periodic=False)
    smooth = torch.nn.functional.conv1d(curve, (kernel / kernel.sum())[None, None], padding="same")[0, 0]
    return smooth[rate // 6 : rate // 6 + frames] * 1.4  # interpolating and smoothing cost this much


def _flutter(frames: int, columns: int, per_second: float, rate: int, generator: torch.Generator) -> Tensor:
    """Independent random curves [F, columns] of unit deviation through `per_second` random points a second."""
    points = torch.randn(1, columns, math.ceil(frames * per_second / rate) + 2, generator=generator)
    at = torch.arange(frames) * per_second / rate
    left = at.long()
    part = _ease(at - left)
    curve = points[0][:, left] * (1 - part) + points[0][:, left + 1] * part
    return curve.T * 1.18  # what lies between two points is smaller


def _resonances() -> Tensor:
    """A fixed random curve over pitch in steps of 5 cents, 12 octaves, with a mean slope of 1 dB per cent.

    It stands for the narrow resonances of a wooden body or a tube. Their true places are not known, but the ear
    notices that partials rise and fall separately in vibrato, not where each resonance lies.
    """
    noise = torch.randn(1, 1, 12 * 240 + 40, generator=torch.Generator().manual_seed(11))
    kernel = torch.exp(-0.5 * (torch.arange(-20, 21) / 6.0) ** 2)  # about 30 cents wide
    curve = torch.nn.functional.conv1d(noise, kernel[None, None])[0, 0]
    return curve / (curve.diff() / 5).std()


RESONANCES = _resonances()


class Performer:
    """Turns the one note length an instrument was trained on into any length.

    The network is only asked about notes held for `held` seconds. A shorter note follows that
    note until its own note-off and then fades the way the trained note fades; a longer one
    keeps the sound it had at `held`, or keeps dying away if the instrument `decays`. Outside the
    trained pitches or velocities, the nearest trained tone is played at the requested pitch.
    """

    REMEMBERED = 48  # notes; each takes 0.6 to 0.8 MB on the device
    HARD = 115.0  # velocity of the loudest recordings
    SKIP = 0.12  # seconds of attack that a slurred note leaves out
    EDGE = 300.0  # Hz below Nyquist in which harmonics fade; a bend would switch them on and off

    def __init__(
        self, model: HarmonicNoiseInstrument, held: float = 3.0, softest: float = 25.0,
        dynamics: float = 0.0, decays: bool = False, extra: tuple[float, ...] = (),
    ) -> None:
        """`dynamics` adds loudness (velocity / 127) ** dynamics, for instruments whose
        recordings change tone but not level with velocity. 2 is the usual MIDI curve.
        `extra` holds the model's further inputs, such as the share of each vowel."""
        if len(extra) != model.config.n_extra:
            raise ValueError(f"the instrument needs {model.config.n_extra} extra inputs, got {len(extra)}")
        self.extra = torch.tensor([extra]) if extra else None
        self.model, self.synth = model, model.synth
        self.softest, self.dynamics, self.decays = softest, dynamics, decays
        self.device = next(model.parameters()).device
        self.rate = self.synth.control_rate
        self.held = round(held * self.rate)
        self.release = round(model.config.max_release * self.rate)
        self._learned: dict[tuple[float, float], Tensor] = {}
        self._rises: dict[tuple[float, float], int] = {}

    def _learned_note(self, pitch: float, velocity: float) -> Tensor:
        """Levels [F, K + M] of harmonics and noise of the note as trained, envelope included."""
        key = pitch, velocity
        if key not in self._learned:
            low, high = self.model.config.pitch_range
            frames = self.held + self.release + 1
            segment = NoteSegment(
                torch.tensor([min(max(pitch, low), high)]),
                torch.tensor([min(max(velocity, self.softest), 127.0)]),
                torch.tensor([self.held / self.rate]), torch.tensor([0]), frames,
                midi_to_hz(torch.tensor([[float(pitch)]])).expand(1, frames), self.extra,
            ).to(self.device)
            with torch.no_grad():
                params = self.model.predict(segment)
            if len(self._learned) >= self.REMEMBERED:
                del self._learned[next(iter(self._learned))]
            self._learned[key] = torch.cat([params.harmonics[0], params.noise[0]], 1) * params.envelope[0, :, None]
        return self._learned[key]

    def _rise(self, pitch: float, velocity: float) -> int:
        """Frames until the learned note comes within 3 dB of its level between 0.5 and 1 s."""
        key = pitch, velocity
        if key not in self._rises:
            power = self._learned_note(pitch, velocity)[:, : self.synth.n_harmonics].square().sum(1)
            steady = power[self.rate // 2 : self.rate].mean()
            self._rises[key] = int((power[: self.rate] >= steady / 2).int().argmax())
        return self._rises[key]

    def _hurry(self, note: MidiNote, time: Tensor, quick: float) -> Tensor:
        """Frames by which a note runs ahead of the learned one, so that it rises like the loudest."""
        if not quick or note.velocity >= self.HARD:
            return torch.zeros_like(time)
        fast = self._rise(note.pitch, self.HARD)
        late = quick * max(0, self._rise(note.pitch, note.velocity) - fast)
        return (late * (1 - torch.exp(-time / max(fast / 3, 0.01 * self.rate)))).round().long()

    def _body(self, note: MidiNote, index: Tensor) -> Tensor:
        """Levels of a held note at frame numbers `index`, which may lie beyond the trained length."""
        levels = self._learned_note(note.pitch, note.velocity)
        body = levels[index.clamp_max(self.held)] * (note.velocity / 127) ** self.dynamics
        if self.decays and int(index[-1]) > self.held:  # continue the mean slope of the last trained second
            harmonics = levels[:, : self.synth.n_harmonics]
            before, last = (harmonics[at].norm().clamp_min(1e-9) for at in (self.held - self.rate, self.held))
            slope = ((last / before).log() / self.rate).clamp_max(0)
            body = body * (slope * (index - self.held).clamp_min(0)).exp()[:, None]
        return body

    def _tilt(self, level: Tensor, per_octave: Tensor) -> Tensor:
        """Gain [F, K + M] that changes the level and, by octave above the fundamental, the tone (dB)."""
        octave = torch.arange(1, self.synth.n_harmonics + 1, device=self.device).float().log2()
        octave = torch.cat([octave, octave.new_full((self.synth.n_noise_bands,), 2.0)])
        return 10 ** ((level[:, None] + per_octave[:, None] * octave) / 20)

    def _resonate(self, written: Tensor, cents: Tensor) -> Tensor:
        """[F, K] dB, for slopes of 1 dB per cent: how resonances change partials that leave their written pitch."""
        curve = RESONANCES.to(self.device)
        partial = 1200 * torch.arange(1, self.synth.n_harmonics + 1, device=self.device).float().log2()

        def at(pitch: Tensor) -> Tensor:
            place = ((pitch[:, None] + partial) / 5).clamp(0, len(curve) - 2)
            left = place.long()
            return torch.lerp(curve[left], curve[left + 1], place - left)

        return at(cents) - at(written)

    def parameters(self, notes: list[MidiNote], style: Style = Style(), seed: int = 0) -> SynthParams:
        """Synthesis parameters of one note, or of several slurred notes, release included."""
        chance = torch.Generator().manual_seed(seed)
        starts = [round((n.start - notes[0].start) * self.rate) for n in notes]
        off = max(starts[-1] + max(1, round(notes[-1].duration * self.rate)), 1)
        time = torch.arange(off + 1, device=self.device)
        levels, cents, shake = None, None, torch.zeros(off + 1, device=self.device)
        for i, (note, start) in enumerate(zip(notes, starts)):
            end = starts[i + 1] if i + 1 < len(notes) else off
            different = torch.randn(3, generator=chance).to(self.device) * style.vary
            index = (time - start).clamp_min(0)
            index = index + self._hurry(note, index, style.quick) + (round(self.SKIP * self.rate) if i else 0)
            tone = self._body(note, index) * self._tilt(0.5 * different[:1], 0.7 * different[1:2])
            if style.stroke:
                other = style.stroke * torch.randn(tone.shape[1] + 1, generator=chance).to(self.device)
                count = self.synth.n_harmonics
                before = tone[:, :count].square().sum()
                tone = tone * 10 ** (other[:-1] / 20)
                # Another colour, not another loudness: that is what `vary` is for.
                tone = tone * (before / tone[:, :count].square().sum().clamp_min(1e-12)).sqrt()
                different = different + other[-1] / 1.5  # about a cent for every dB
            local, length = (time - start) / self.rate, (end - start) / self.rate
            if style.swell and length > 0.5:
                shape = style.swell * (torch.sin(math.pi * (local / length).clamp(0, 1)) - 0.5)
                tone = tone * self._tilt(shape, 0.3 * shape)
            if style.bow:
                scratch = style.bow * torch.exp(-local.clamp_min(0) / 0.06) * (local >= 0)
                tone = torch.cat([tone[:, : self.synth.n_harmonics],
                                  tone[:, self.synth.n_harmonics :] * 10 ** (scratch[:, None] / 20)], 1)
            pitch = 100.0 * note.pitch + 1.5 * different[2].expand(off + 1)
            if levels is None:
                levels, cents = tone, pitch
            else:
                turn = _ease((time - start) / max(1, min(style.glide * self.rate, (end - start) / 2)))
                levels = levels + (tone - levels) * turn[:, None]
                levels = levels * (1 - 0.6 * turn * (1 - turn))[:, None]  # the tongue or finger is heard slightly
                cents = cents + (pitch - cents) * turn
            if style.vibrato and end - start > 0.4 * self.rate:  # sets in late and stops with the note
                shake = shake + style.vibrato * _ease((local - 0.25) / 0.45) * _ease((end - time) / (0.06 * self.rate)
                                                                                 + (i + 1 == len(notes))) * (time <= end)
        learned = self._learned_note(notes[-1].pitch, notes[-1].velocity)
        fade = (learned[self.held + 1 :] / learned[self.held].clamp_min(1e-9)).clamp_max(1)
        # Training ignores what follows the end of a sound, and there the network often grows loud again or
        # stops short of silence. So a release never rises, and its second half goes to zero.
        place = torch.arange(1, len(fade) + 1, device=self.device) / len(fade)
        fade = fade.cummin(0).values * torch.cos(math.pi * (place - 0.5).clamp_min(0))[:, None] ** 2
        levels = torch.cat([levels, levels[-1] * fade])
        frames = len(levels)

        def lengthen(x: Tensor) -> Tensor:
            return torch.cat([x, x[-1:].expand(frames - len(x))])

        cents, shake = lengthen(cents), lengthen(shake)
        written = cents
        measured = getattr(self.model, "motion", None) if style.motion else None
        if style.vibrato:
            speed = 5.3 * style.speed + 0.35 * _wander(frames, self.rate, chance).to(self.device)
            shake = shake * (1 + 0.3 * _wander(frames, self.rate, chance).to(self.device)).clamp(0.2, 1.8)
            swing = torch.sin(2 * math.pi * wrapped_cumsum(speed / self.rate))
            cents = cents + shake * swing
            if not measured:  # else the resonances do it, for each partial differently
                levels = levels * self._tilt(0.03 * shake * swing, 0.01 * shake * swing)
        if style.drift_cents:
            cents = cents + style.drift_cents * _wander(frames, self.rate, chance).to(self.device)
        if style.drift_db and not measured:  # the measured motion holds the slow changes too
            change = style.drift_db * _wander(frames, self.rate, chance).to(self.device)
            levels = levels * self._tilt(change, 0.25 * change)
        if style.jitter:
            cents = cents + style.jitter * _flutter(frames, 1, 24, self.rate, chance)[:, 0].to(self.device)
        if style.scoop:  # mostly from below
            miss = style.scoop * (0.9 * float(torch.randn(1, generator=chance).clamp(-2, 2)) - 0.7)
            cents = cents + miss * torch.exp(-torch.arange(frames, device=self.device) / (0.06 * self.rate))
        if measured:
            count = self.synth.n_harmonics
            own = style.motion * wander(measured, frames, count, self.rate, chance).to(self.device)
            body = float(measured["body"]) or style.body
            own = own + style.motion * body * self._resonate(written, cents)
            levels = torch.cat([levels[:, :count] * 10 ** (own / 20), levels[:, count:]], 1)
        elif style.alive or style.body:
            count = self.synth.n_harmonics
            own = levels.new_zeros(frames, count)
            if style.alive:
                own = style.alive * (0.65 * _flutter(frames, count, 4, self.rate, chance)
                                     + 0.75 * _flutter(frames, count, 20, self.rate, chance)).to(self.device)
            if style.body:
                own = own + style.body * self._resonate(written, cents)
            levels = torch.cat([levels[:, :count] * 10 ** (own / 20), levels[:, count:]], 1)
        if style.tilt:
            octaves = levels.new_full((1,), style.tilt)
            levels = levels * self._tilt(-1.5 * octaves, octaves)  # about as loud as before
        harmonics, noise = levels.split([self.synth.n_harmonics, self.synth.n_noise_bands], 1)
        cents = cents + style.detune
        if style.size != 1:
            source = (torch.arange(1, self.synth.n_harmonics + 1, device=self.device) / style.size - 1)
            source = source.clamp(0, self.synth.n_harmonics - 1)
            below = source.long().clamp_max(self.synth.n_harmonics - 2)
            log = harmonics.clamp_min(1e-7).log()
            harmonics = torch.lerp(log[:, below], log[:, below + 1], source - below).exp()
        f0 = midi_to_hz(cents / 100)[None]
        if style != Style() or len(notes) > 1:  # the pitch moves
            number = torch.arange(1, self.synth.n_harmonics + 1, device=self.device)
            room = self.synth.sample_rate / 2 - f0[0, :, None] * number
            harmonics = harmonics * (room / self.EDGE).clamp(0, 1)
        return SynthParams(f0, harmonics[None], torch.ones_like(f0), noise[None])

    def play(self, notes: list[MidiNote], style: Style = Style(), seed: int = 0) -> Tensor:
        """One note, or several slurred ones, as [T] samples on the CPU."""
        params = self.parameters(notes, style, seed)
        # Harmonics that are above hearing range all the time would cost memory and give silence.
        audible = int(self.synth.sample_rate / 2 / float(params.f0.min())) + 1
        params.harmonics = params.harmonics[..., :audible]
        generator = torch.Generator().manual_seed(seed)
        state: SynthState | None = None
        blocks = []
        size = BLOCK_FRAMES["cuda" if self.device.type == "cuda" else "cpu"]
        for at in range(0, params.f0.shape[1] - 1, size):
            cut = slice(at, at + size + 1)  # neighbouring blocks share a frame
            part = SynthParams(params.f0[:, cut], params.harmonics[:, cut],
                               params.envelope[:, cut], params.noise[:, cut])
            noise = white_noise(1, (part.f0.shape[1] - 1) * self.synth.hop, generator, self.device)
            audio, state = synthesize(part, noise, self.synth, state)
            blocks.append(audio[0].cpu())
        return torch.cat(blocks)

    def perform(self, notes: list[MidiNote], first_seed: int = 0, style: Style = Style()) -> Tensor:
        """Mix all notes into [T] samples. Each has its own noise; nothing is normalised."""
        mix = _Mix(1, self._length(notes))
        self._add(mix, notes, first_seed, style)
        return mix.result()[0]

    def _length(self, notes: list[MidiNote]) -> int:
        """Samples that surely hold the notes and their release."""
        return round((max((n.start + n.duration for n in notes), default=-1.0) + 1) * self.synth.sample_rate
                     + self.release * self.synth.hop)

    def _add(self, mix: _Mix, notes: list[MidiNote], first_seed: int, style: Style, gain: Tensor | None = None) -> None:
        for i, phrase in enumerate(slurs(notes) if style.legato else [[n] for n in notes]):
            mix.add(round(phrase[0].start * self.synth.sample_rate), self.play(phrase, style, first_seed + i), gain)

    def forget(self) -> None:
        """Free the remembered notes. They are computed again when needed."""
        self._learned.clear()

    def ensemble(self, notes: list[MidiNote], players: int, first_seed: int = 0, style: Style = Style(),
                 width: float = 0.8) -> Tensor:
        """The same notes by several players, as [2, T].

        Everyone has their own body size, brightness, tuning, timing, vibrato and place. Together they are about
        as loud as one player.
        """
        chance = torch.Generator().manual_seed(first_seed)
        mix = _Mix(2, self._length(notes))
        for i in range(players):
            tuning, size, late = torch.randn(3, generator=chance).clamp(-2, 2).tolist()
            quick, bright = torch.randn(2, generator=chance).clamp(-2, 2).tolist()
            own = replace(style, speed=style.speed * (1 + 0.08 * quick), tilt=style.tilt + 0.9 * bright,
                          swell=style.swell * (0.3 + 1.4 * float(torch.rand(1, generator=chance))), detune=style.detune + 6 * tuning, size=style.size * (1 + 0.035 * size),
                          vibrato=style.vibrato * (0.7 + 0.6 * float(torch.rand(1, generator=chance))))
            jitter = (0.022 * torch.randn(len(notes), generator=chance).clamp(-2, 2) + 0.014 * late).tolist()
            moved = [replace(n, start=max(0.0, n.start + j)) for n, j in zip(notes, jitter)]
            if style.breath and players > 2:
                moved = breathe(moved, style.breath, chance)
            place = width * (2 * i / (players - 1) - 1) if players > 1 else 0.0
            sides = pan(torch.ones(1), place)[:, 0] / players**0.5
            self._add(mix, moved, first_seed + 1000 * (i + 1), own, sides)
        return mix.result()


class Singer(Performer):
    """A singer of `lnae.models.vocal_tract`. A choir is made of different people, each with a `place` from -1 to 1."""

    def __init__(self, model: VocalTract, place: float = 0.0, **settings: float) -> None:
        super().__init__(model, **settings)
        self.place = place

    def _resonate(self, written: Tensor, cents: Tensor) -> Tensor:
        """Vibrato moves the partials along the true resonances of this throat."""
        number = torch.arange(1, self.synth.n_harmonics + 1, device=self.device)
        note, moved = (midi_to_hz(c[:, None] / 100) for c in (written, cents))
        return self.model.at(moved * number, note) - self.model.at(note * number, note)

    def ensemble(self, notes: list[MidiNote], players: int = 1, first_seed: int = 0, style: Style = Style(),
                 width: float = 0.8) -> Tensor:
        """This one person in a choir, as [2, T]; `players` is ignored."""
        if style.breath:
            notes = breathe(notes, style.breath, torch.Generator().manual_seed(first_seed + 7))
        return pan(super().ensemble(notes, 1, first_seed, style)[0], width * self.place)


def breathe(notes: list[MidiNote], lasts: float, chance: torch.Generator, pause: float = 0.3) -> list[MidiNote]:
    """One singer's notes with short gaps for breath, before the air runs out, and ends that differ a little."""
    def draw(low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(1, generator=chance))

    result = []
    air = draw(0.2, 1.0) * lasts  # so that the singers do not start in step
    last_end = 0.0
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    for note, after in zip(ordered, [*ordered[1:], None]):
        if note.start - last_end > pause:
            air = max(air, draw(0.7, 1.2) * lasts)  # a rest in the music was enough
        end = note.start + max(0.05, note.duration - draw(0.0, 0.05))
        start = note.start
        while end - start > air + pause + 0.3 and air > 0.3:
            result.append(replace(note, start=start, duration=air))
            start += air + pause
            air = draw(0.7, 1.2) * lasts
        air -= end - start
        follows = after is not None and after.start - end < pause
        if follows and air < 0.6 and end - start > 2 * pause:  # breathe before the next note
            end -= pause
            air = draw(0.7, 1.2) * lasts
        result.append(replace(note, start=start, duration=end - start))
        last_end = end
    return result


def slurs(notes: list[MidiNote]) -> list[list[MidiNote]]:
    """Join single notes that nearly touch. Chords, repeated notes and leaps above an octave start anew."""
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    ends = [n.start + n.duration for n in notes]

    def alone(i: int) -> bool:
        return all(abs(ends[j] - notes[i].start) < 0.09 or ends[j] < notes[i].start or notes[j].start >= ends[i] - 0.09
                   for j in range(max(0, i - 8), min(len(notes), i + 9)) if j != i)

    phrases: list[list[MidiNote]] = []
    for i, note in enumerate(notes):
        gap = note.start - ends[i - 1] if i else 1.0
        joined = (i > 0 and -0.09 < gap < max(0.04, 0.12 * notes[i - 1].duration) and alone(i) and alone(i - 1)
                  and note.start > notes[i - 1].start and 0 < abs(note.pitch - notes[i - 1].pitch) <= 12)
        if joined:
            phrases[-1].append(note)
        else:
            phrases.append([note])
    return phrases


class DrumKit:
    """Plays General MIDI drum notes with `lnae.dsp.drums`. Durations are ignored."""

    # Drums the kit does not have -> the nearest one it has.
    NEAREST = {35: 36, 40: 38, 44: 42, 41: 45, 43: 45, 48: 50, 52: 49, 53: 51, 55: 49, 57: 49, 59: 51,
               54: 42, 69: 70, 82: 70}

    # Places as heard from the audience; everything else is in the centre.
    PLACES = {DRUMS["hat"]: 0.35, DRUMS["openhat"]: 0.35, DRUMS["shaker"]: 0.5, DRUMS["ride"]: -0.4,
              DRUMS["crash"]: -0.5, DRUMS["hightom"]: 0.3, DRUMS["midtom"]: -0.1, DRUMS["lowtom"]: -0.45,
              DRUMS["rim"]: 0.15, DRUMS["taiko"]: -0.2, DRUMS["midtaiko"]: 0.2, DRUMS["hightaiko"]: 0.4}

    def __init__(self, sample_rate: int, dance: bool = False) -> None:
        self.sample_rate, self.dance = sample_rate, dance

    def perform(self, notes: list[MidiNote], first_seed: int = 0) -> Tensor:
        """Mix all hits into stereo [2, T] samples; unknown drums are silent."""
        ordered = sorted(notes, key=lambda n: n.start)
        mix = _Mix(2, round((ordered[-1].start + 3) * self.sample_rate) if ordered else 0)
        for index, note in enumerate(ordered):
            drum = self.NEAREST.get(note.pitch, note.pitch)
            if drum not in DRUMS.values():
                continue
            audio = drum_hit(drum, note.velocity, self.sample_rate, first_seed + index, self.dance)
            if drum == DRUMS["openhat"]:  # the next closed hat stops it
                close = next((n.start for n in ordered[index + 1 :] if n.start > note.start
                              and self.NEAREST.get(n.pitch, n.pitch) == DRUMS["hat"]), None)
                if close is not None:
                    since = torch.arange(len(audio)) / self.sample_rate - (close - note.start)
                    audio = audio * (1 - since / 0.01).clamp(0, 1)
            mix.add(round(note.start * self.sample_rate), audio, pan(torch.ones(1), self.PLACES.get(drum, 0.0))[:, 0])
        return mix.result()


class Timpani:
    """Plays kettledrums at the written pitches with `lnae.dsp.measured`. They ring on; durations are ignored."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate

    def perform(self, notes: list[MidiNote], first_seed: int = 0) -> Tensor:
        """Mix all strokes into [T] samples."""
        ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
        mix = _Mix(1, round((ordered[-1].start + 6) * self.sample_rate) if ordered else 0)
        for i, n in enumerate(ordered):
            mix.add(round(n.start * self.sample_rate), timpani_hit(n.pitch, n.velocity, self.sample_rate, first_seed + i))
        return mix.result()[0]


class SynthPlayer:
    """Plays a synthesiser of `lnae.dsp.synths`. Touching single notes become one gliding sound if `legato`."""

    def __init__(self, name: str, sample_rate: int) -> None:
        self.name, self.sample_rate = name, sample_rate

    def perform(self, notes: list[MidiNote], first_seed: int = 0, legato: bool = False, vibrato: float = 0.0,
                glide: float = 0.05) -> Tensor:
        """Mix all notes into stereo [2, T] samples."""
        ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
        mix = _Mix(2, round((max(n.start + n.duration for n in ordered) + 1) * self.sample_rate) if ordered else 0)
        for i, phrase in enumerate(slurs(ordered) if legato else [[n] for n in ordered]):
            begin = phrase[0].start
            audio = synth_tone(self.name, [(n.start - begin, float(n.pitch)) for n in phrase],
                               phrase[-1].start + phrase[-1].duration - begin, phrase[0].velocity, self.sample_rate,
                               first_seed + i, glide, vibrato)
            mix.add(round(begin * self.sample_rate), audio)
        return mix.result()


class StruckPlayer:
    """Plays pianos, harps and bars with `lnae.dsp.struck`.

    `damping` is the time in seconds in which the damper silences middle C, longer for low notes; 0 lets every note
    ring. Notes above `undamped` have no damper, like the top of a piano. The same key struck again ends its old sound.
    """

    def __init__(self, path: Path, sample_rate: int, damping: float = 0.0, undamped: float = 128) -> None:
        self.model, self.sample_rate = load_struck(path), sample_rate
        self.damping, self.undamped = damping, undamped
        self.provenance = Provenance(**self.model.provenance)

    def perform(self, notes: list[MidiNote], first_seed: int = 0, mute: float = 0.0) -> Tensor:
        """Mix all notes into stereo [2, T] samples."""
        ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
        mix = _Mix(2, round((max(n.start + n.duration for n in ordered) + 1) * self.sample_rate) if ordered else 0)
        again: dict[int, float] = {}
        ends = []
        for n in reversed(ordered):
            ends.append(again.get(n.pitch, math.inf) - n.start)
            again[n.pitch] = n.start
        for i, (n, until) in enumerate(zip(ordered, reversed(ends))):
            damping = self.damping * 2 ** ((60 - n.pitch) / 24) if n.pitch < self.undamped else 0.0
            held = n.duration if damping else math.inf
            if until < held:
                held, damping = until, damping or 0.15
            audio = struck_note(self.model, float(n.pitch), float(n.velocity), held, self.sample_rate, first_seed + i,
                                damping if held < math.inf else 0.0, mute)
            mix.add(round(n.start * self.sample_rate), audio)
        return mix.result()
