"""Phase 5: one recorded NSynth instrument behind the same interface as the synthetic one.

Targets are estimates from `analyse_note`, not ground truth. `prepare` analyses the notes once
and writes a single .pt file, which `RecordedDataset` loads.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.wav import read_wav
from lnae.datasets.analysis import analyse_note
from lnae.datasets.provenance import Provenance
from lnae.datasets.synthetic import Batch, NoteDataset, midi_to_hz, note_segment
from lnae.dsp import SynthConfig, SynthParams

NSYNTH_HELD_SECONDS = 3.0
MAX_DETUNE_CENTS = 50.0


@dataclass(frozen=True)
class RecordedConfig:
    instrument: str
    root: str = "data/nsynth"
    # 128 harmonics reach 8 kHz down to MIDI pitch 35.
    synth: SynthConfig = SynthConfig(n_harmonics=128)
    val_pitches: tuple[int, ...] = ()
    test_pitches: tuple[int, ...] = ()
    test_velocities: tuple[int, ...] = (75,)
    pitches: tuple[int, int] = (0, 127)  # notes outside are left out


def split_of(pitch: int, velocity: int, config: RecordedConfig) -> str:
    """By pitch and velocity only, so no split shares a (pitch, velocity) pair."""
    if pitch in config.test_pitches:
        return "test_pitch"
    if velocity in config.test_velocities:
        return "test_velocity"
    return "val" if pitch in config.val_pitches else "train"


def to_target(amplitudes: Tensor, noise: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Split measured levels into envelope (0 to 1), harmonics and noise before the envelope."""
    level = amplitudes.square().sum(-1).sqrt()
    envelope = level / level.max()
    gain = envelope.clamp_min(1e-3).unsqueeze(-1)  # silent frames stay finite
    # Breath noise can outlast the tone; the engine cannot make it louder than 2 x envelope.
    return envelope, amplitudes / gain, (noise / gain).clamp_max(2.0)


def prepare(config: RecordedConfig, out: Path, device: str) -> list[str]:
    """Analyse every note, write `out`, and return a message per rejected note."""
    notes, rejected = [], []
    for path in sorted(Path(config.root).glob(f"*/{config.instrument}-*.wav")):
        pitch, velocity = (int(x) for x in path.stem.split("-")[1:])
        if not config.pitches[0] <= pitch <= config.pitches[1]:
            continue
        audio, rate = read_wav(path)
        if rate != config.synth.sample_rate:
            raise ValueError(f"{path.name}: {rate} Hz, expected {config.synth.sample_rate}")
        nominal = float(midi_to_hz(torch.tensor(float(pitch))))
        result = analyse_note(audio.to(device), nominal, config.synth)
        cents = float(1200 * torch.log2(torch.tensor(result.f0 / nominal)))
        if abs(cents) > MAX_DETUNE_CENTS:
            rejected.append(f"{path.name}: {cents:+.0f} cents from its label")
            continue
        envelope, harmonics, noise = to_target(result.amplitudes, result.noise)
        notes.append({
            "file": path.name, "pitch": pitch, "velocity": velocity, "duration": NSYNTH_HELD_SECONDS,
            "split": split_of(pitch, velocity, config), "cents": cents, "wobble": result.wobble_cents,
            "audio": audio, "f0": result.track.cpu(), "envelope": envelope.cpu(),
            "harmonics": harmonics.cpu(), "noise": noise.cpu(), "reliable": result.reliable.cpu(),
        })
    if not notes:
        raise FileNotFoundError(f"no notes of {config.instrument} in {config.root}")
    provenance = Provenance(f"nsynth/{config.instrument}", "NSynth, Google Magenta", "CC BY 4.0", False)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"notes": notes, "synth": asdict(config.synth), "provenance": asdict(provenance)}, out)
    return rejected


class RecordedDataset(NoteDataset):
    """Batches carry the measured pitch track, so models are compared on timbre, not on pitch."""

    def __init__(self, path: str | Path, val_velocities: Iterable[int] = ()) -> None:
        state = torch.load(path, weights_only=True)
        self.provenance = Provenance(**state["provenance"])
        self.synth = SynthConfig(**state["synth"])
        self.val_velocities = tuple(val_velocities)
        self.splits = {}
        for note in state["notes"]:
            moved = note["split"] == "train" and note["velocity"] in self.val_velocities
            self.splits.setdefault("val" if moved else note["split"], []).append(note)

    def _batch(self, notes: list[dict], starts: list[int], n_frames: int, device: str) -> Batch:
        hop = self.synth.hop

        def frames(key: str) -> Tensor:
            return torch.stack([n[key][s : s + n_frames] for n, s in zip(notes, starts)]).to(device)

        audio = torch.stack([n["audio"][s * hop : (s + n_frames - 1) * hop] for n, s in zip(notes, starts)])
        segment = note_segment(notes, torch.tensor(starts), n_frames).to(device)
        segment.track = frames("f0")
        target = SynthParams(segment.track, frames("harmonics"), frames("envelope"), frames("noise"))
        return Batch(segment, audio.to(device), target, frames("reliable"))


def load_dataset(
    path: str, val_velocities: tuple[int, ...] = (), all_notes: bool = False
) -> NoteDataset:
    """A prepared recording (.pt) or a generated synthetic dataset (folder)."""
    kind = RecordedDataset if path.endswith(".pt") else NoteDataset
    dataset = kind(path, val_velocities)
    if all_notes:
        dataset.use_all_notes()
    return dataset
