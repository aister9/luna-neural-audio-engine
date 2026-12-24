"""Phase 3: a self-defined synthetic instrument and its dataset.

The instrument is a closed-form function, so the true synthesis parameters are known at
any time, pitch and velocity. No third-party audio is involved.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.wav import read_wav, write_wav
from lnae.datasets.provenance import Provenance
from lnae.dsp import SynthConfig, SynthParams, SynthState, adsr, synthesize, white_noise

CONTROL_NAMES = ("time", "pitch", "velocity", "time_since_release")


def midi_to_hz(pitch: Tensor) -> Tensor:
    return 440 * 2 ** ((pitch - 69) / 12)


@dataclass
class NoteSegment:
    """A window of `n_frames` control frames that starts `start_frame` into each note."""

    pitch: Tensor  # [B] MIDI number
    velocity: Tensor  # [B] 0-127
    gate: Tensor  # [B] note-off time, seconds
    start_frame: Tensor  # [B] int64
    n_frames: int
    track: Tensor | None = None  # [B, F] measured pitch in Hz; None means the exact MIDI pitch
    extra: Tensor | None = None  # [B, E] further constant controls from 0 to 1, such as the vowel

    def to(self, device: torch.device | str) -> NoteSegment:
        moved = (x.to(device) for x in (self.pitch, self.velocity, self.gate, self.start_frame))
        track = None if self.track is None else self.track.to(device)
        extra = None if self.extra is None else self.extra.to(device)
        return NoteSegment(*moved, self.n_frames, track, extra)

    def times(self, control_rate: int) -> Tensor:
        """Absolute note time of every frame, [B, F] seconds."""
        offsets = torch.arange(self.n_frames, device=self.pitch.device)
        return (self.start_frame.unsqueeze(1) + offsets).float() / control_rate

    def controls(self, control_rate: int, max_release: float) -> Tensor:
        """Network inputs [B, F, 4 + E]: CONTROL_NAMES, then `extra`.

        Time and time-since-release together determine the full note state, so a segment
        cut from the middle of a note is unambiguous.
        """
        t = self.times(control_rate)
        released = (t - self.gate.unsqueeze(1)).clamp(0, max_release)
        columns = (t, self.pitch[:, None].expand_as(t), self.velocity[:, None].expand_as(t), released)
        controls = torch.stack(columns, dim=-1)
        if self.extra is None:
            return controls
        return torch.cat([controls, self.extra[:, None].expand(-1, self.n_frames, -1)], dim=-1)

    def f0(self) -> Tensor:
        if self.track is not None:
            return self.track
        return midi_to_hz(self.pitch).unsqueeze(1).expand(-1, self.n_frames)

    def initial_state(self, synth: SynthConfig) -> SynthState:
        """Oscillator phase at the segment start (FP64 only to jump there exactly)."""
        cycles = midi_to_hz(self.pitch).double() * self.start_frame * synth.hop / synth.sample_rate
        return SynthState(phase=(cycles % 1).float())


@dataclass(frozen=True)
class SyntheticInstrument:
    instrument_id: str = "synthetic_001"
    gain: float = 0.2
    decay: float = 0.15
    sustain: float = 0.7
    release: float = 0.3

    def adsr_times(self, velocity: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        v = velocity / 127
        attack = 0.06 - 0.045 * v  # harder notes speak faster
        full = torch.full_like
        return attack, full(v, self.decay), full(v, self.sustain), full(v, self.release)

    def parameters(self, notes: NoteSegment, synth: SynthConfig) -> SynthParams:
        """Ground-truth synthesis parameters."""
        t = notes.times(synth.control_rate)
        v = (notes.velocity / 127)[:, None, None]
        f0 = notes.f0()
        k = torch.arange(1, synth.n_harmonics + 1, device=t.device, dtype=torch.float32)
        time = t.unsqueeze(-1)

        rolloff = k ** -(2.2 - v)  # harder notes are brighter
        parity = torch.where(k % 2 == 0, 0.45, 1.0)
        formant = 1 + 1.5 * torch.exp(-(((f0.unsqueeze(-1) * k - 1800) / 500) ** 2))
        damping = torch.exp(-time * (0.4 + 0.12 * k))
        harmonics = self.gain * v**1.5 * rolloff * parity * formant * damping

        band = torch.linspace(0, 1, synth.n_noise_bands, device=t.device)
        shape = torch.exp(-(((band - 0.35) / 0.25) ** 2))
        noise = v * shape * (0.01 + 0.12 * torch.exp(-30 * time))
        envelope = adsr(t, *self.adsr_times(notes.velocity), notes.gate)
        return SynthParams(f0, harmonics, envelope, noise)


@dataclass(frozen=True)
class DatasetConfig:
    root: str = "data/synthetic_001"
    seed: int = 9110
    synth: SynthConfig = field(default_factory=SynthConfig)
    pitch_low: int = 48
    n_pitches: int = 36
    velocities: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 127)
    durations: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
    tail: float = 0.052  # silence after the release, seconds
    test_pitches: tuple[int, ...] = (51, 57, 63, 69, 75, 81)
    test_velocities: tuple[int, ...] = (80,)
    val_fraction: float = 0.1


def plan_notes(config: DatasetConfig) -> list[dict]:
    """Every note with its split.

    Splits are by pitch or velocity, never by duration: two durations of the same pitch
    and velocity are identical until note-off, so splitting them would leak.
    """
    pitches = range(config.pitch_low, config.pitch_low + config.n_pitches)
    seen = [(p, v) for p in pitches for v in config.velocities
            if p not in config.test_pitches and v not in config.test_velocities]
    order = torch.randperm(len(seen), generator=torch.Generator().manual_seed(config.seed))
    val = {seen[i] for i in order[: round(config.val_fraction * len(seen))].tolist()}
    notes = []
    for pitch in pitches:
        for velocity in config.velocities:
            for duration in config.durations:
                if pitch in config.test_pitches:
                    split = "test_pitch"
                elif velocity in config.test_velocities:
                    split = "test_velocity"
                else:
                    split = "val" if (pitch, velocity) in val else "train"
                notes.append({
                    "file": f"wav/p{pitch:03d}_v{velocity:03d}_d{duration:g}.wav",
                    "pitch": pitch, "velocity": velocity, "duration": duration,
                    "seed": config.seed + len(notes), "split": split,
                })
    return notes


def note_segment(notes: list[dict], start_frame: Tensor, n_frames: int) -> NoteSegment:
    def column(key: str) -> Tensor:
        return torch.tensor([float(n[key]) for n in notes])

    if "offset" in notes[0]:  # cut from a longer sound: the first frame is not the onset
        start_frame = start_frame + torch.tensor([n["offset"] for n in notes])
    extra = torch.tensor([n["extra"] for n in notes]) if "extra" in notes[0] else None
    return NoteSegment(column("pitch"), column("velocity"), column("duration"), start_frame, n_frames, extra=extra)


def generate_dataset(config: DatasetConfig, device: str, batch_size: int = 8) -> Path:
    """Render all notes to WAV plus a manifest holding their true parameters."""
    root, synth, instrument = Path(config.root), config.synth, SyntheticInstrument()
    notes = plan_notes(config)
    for duration in config.durations:
        group = [n for n in notes if n["duration"] == duration]
        n_frames = round((duration + instrument.release + config.tail) * synth.control_rate) + 1
        for i in range(0, len(group), batch_size):
            batch = group[i : i + batch_size]
            segment = note_segment(batch, torch.zeros(len(batch), dtype=torch.long), n_frames)
            noise = torch.cat([
                white_noise(1, (n_frames - 1) * synth.hop, torch.Generator().manual_seed(n["seed"]))
                for n in batch
            ])
            segment = segment.to(device)
            audio, _ = synthesize(instrument.parameters(segment, synth), noise.to(device), synth)
            names = ("attack", "decay", "sustain", "release")
            values = torch.stack(instrument.adsr_times(segment.velocity), dim=1).tolist()
            for note, signal, row in zip(batch, audio.cpu(), values, strict=True):
                if write_wav(root / note["file"], signal, synth.sample_rate):
                    raise RuntimeError(f"{note['file']} clipped; lower the instrument gain")
                note["adsr"] = {k: round(x, 6) for k, x in zip(names, row, strict=True)}
                note["peak"] = round(float(signal.abs().max()), 6)
    provenance = Provenance(instrument.instrument_id, "self_generated_dsp", "project-owned", True)
    manifest = {
        "provenance": asdict(provenance),
        "instrument": asdict(instrument),
        "synth": asdict(synth),
        "notes": notes,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


@dataclass
class Batch:
    segment: NoteSegment
    audio: Tensor  # [B, T]
    target: SynthParams
    reliable: Tensor | None = None  # [B, F, K] harmonics whose target can be trusted


class NoteDataset:
    """All notes in RAM (about 150 MB). Batches are a pure function of (seed, step)."""

    all_notes = False  # True once `use_all_notes` ran

    def use_all_notes(self) -> None:
        """Train on every split. The other splits stay, but no longer measure generalisation."""
        self.splits["train"] = [note for notes in self.splits.values() for note in notes]
        self.all_notes = True

    def __init__(self, root: str | Path, val_velocities: tuple[int, ...] = ()) -> None:
        """Training notes at any of `val_velocities` move to the validation split."""
        manifest = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
        self.provenance = Provenance(**manifest["provenance"])
        self.instrument = SyntheticInstrument(**manifest["instrument"])
        self.synth = SynthConfig(**manifest["synth"])
        self.splits: dict[str, list[dict]] = {}
        self.val_velocities = tuple(val_velocities)
        for note in manifest["notes"]:
            if note["split"] == "train" and note["velocity"] in self.val_velocities:
                note["split"] = "val"
            audio, rate = read_wav(Path(root) / note["file"])
            if rate != self.synth.sample_rate:
                raise ValueError(f"{note['file']}: {rate} Hz, expected {self.synth.sample_rate}")
            self.splits.setdefault(note["split"], []).append({**note, "audio": audio})

    def _batch(self, notes: list[dict], starts: list[int], n_frames: int, device: str) -> Batch:
        length = (n_frames - 1) * self.synth.hop
        audio = torch.zeros(len(notes), length)
        for row, note, start in zip(audio, notes, starts, strict=True):
            piece = note["audio"][start * self.synth.hop :][:length]
            row[: len(piece)] = piece
        segment = note_segment(notes, torch.tensor(starts), n_frames).to(device)
        return Batch(segment, audio.to(device), self.instrument.parameters(segment, self.synth))

    def training_batch(
        self, batch_size: int, seconds: float, seed: int, step: int, device: str,
        onset_fraction: float = 0.0,
    ) -> Batch:
        """Random segments. `onset_fraction` of them are forced to begin at the note onset."""
        generator = torch.Generator().manual_seed(seed * 1_000_003 + step)
        pool, n_frames = self.splits["train"], round(seconds * self.synth.control_rate) + 1
        picks = torch.randint(len(pool), (batch_size,), generator=generator).tolist()
        notes = [pool[i] for i in picks]
        starts = []
        for note in notes:
            last = max(0, len(note["audio"]) // self.synth.hop + 1 - n_frames)
            start = int(torch.randint(last + 1, (1,), generator=generator))
            if onset_fraction > 0 and float(torch.rand(1, generator=generator)) < onset_fraction:
                start = 0
            starts.append(start)
        return self._batch(notes, starts, n_frames, device)

    def full_notes(self, split: str, batch_size: int, device: str, most: int = 0) -> list[Batch]:
        """Whole notes, grouped by length so that nothing is padded. `most` > 0 takes that many, evenly spaced."""
        notes = self.splits[split]
        if 0 < most < len(notes):
            notes = [notes[i * len(notes) // most] for i in range(most)]
        groups: dict[int, list[dict]] = {}
        for note in notes:
            groups.setdefault(len(note["audio"]), []).append(note)
        return [
            self._batch(chunk, [0] * len(chunk), length // self.synth.hop + 1, device)
            for length, group in sorted(groups.items())
            for chunk in (group[i : i + batch_size] for i in range(0, len(group), batch_size))
        ]
