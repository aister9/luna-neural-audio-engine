import json
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.datasets.provenance import Provenance, check_purpose
from lnae.datasets.synthetic import (
    DatasetConfig, NoteDataset, SyntheticInstrument, generate_dataset, note_segment, plan_notes,
)
from lnae.dsp import SynthConfig, synthesize

SMALL = {"pitch_low": 60, "n_pitches": 4, "velocities": (40, 80, 120), "durations": (0.5, 1.0),
         "test_pitches": (62,), "test_velocities": (80,), "val_fraction": 0.2}


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data")
    generate_dataset(DatasetConfig(root=str(path), **SMALL), "cpu")
    return path


@pytest.fixture(scope="module")
def dataset(root: Path) -> NoteDataset:
    return NoteDataset(root)


def test_full_plan_has_1152_notes_and_no_leakage() -> None:
    notes = plan_notes(DatasetConfig())
    assert len(notes) == 36 * 8 * 4 == 1152
    pairs = {s: {(n["pitch"], n["velocity"]) for n in notes if n["split"] == s}
             for s in ("train", "val", "test_pitch", "test_velocity")}
    names = list(pairs)
    assert all(not pairs[a] & pairs[b] for i, a in enumerate(names) for b in names[i + 1 :])
    train_pitches = {p for p, _ in pairs["train"]}
    assert not train_pitches & {p for p, _ in pairs["test_pitch"]}
    assert 80 not in {v for _, v in pairs["train"]}


def test_generation_is_reproducible(tmp_path: Path) -> None:
    config = {**SMALL, "n_pitches": 1, "test_pitches": (), "durations": (0.5,)}
    a = generate_dataset(DatasetConfig(root=str(tmp_path / "a"), **config), "cpu")
    b = generate_dataset(DatasetConfig(root=str(tmp_path / "b"), **config), "cpu")
    assert a.read_text() == b.read_text()
    for wav in (tmp_path / "a").rglob("*.wav"):
        assert wav.read_bytes() == (tmp_path / "b" / "wav" / wav.name).read_bytes()


def test_manifest_records_provenance_and_adsr(dataset: NoteDataset) -> None:
    assert dataset.provenance == Provenance("synthetic_001", "self_generated_dsp", "project-owned", True)
    note = dataset.splits["train"][0]
    assert set(note["adsr"]) == {"attack", "decay", "sustain", "release"}


def test_velocity_changes_level_so_notes_are_not_normalised(dataset: NoteDataset) -> None:
    peaks = {n["velocity"]: n["peak"] for n in dataset.splits["test_pitch"] if n["duration"] == 1.0}
    assert peaks[40] < peaks[80] < peaks[120]


def test_true_parameters_reproduce_a_mid_note_segment(dataset: NoteDataset) -> None:
    """Oscillator phase, envelope and decay must all be right when starting mid-note."""
    synth, instrument = dataset.synth, SyntheticInstrument()
    note = next(n for n in dataset.splits["train"] if n["duration"] == 1.0)
    start, n_frames = 201, 101  # crosses the release at frame 250
    segment = note_segment([note], torch.tensor([start]), n_frames)
    full = note_segment([note], torch.tensor([0]), len(note["audio"]) // synth.hop + 1)
    rendered = []
    for seg in (segment, full):
        params = instrument.parameters(seg, synth)
        silence = torch.zeros(1, (seg.n_frames - 1) * synth.hop)
        rendered.append(synthesize(params, silence, synth, seg.initial_state(synth))[0][0])
    piece = rendered[1][start * synth.hop :][: len(rendered[0])]
    assert (rendered[0] - piece).abs().max() < 1e-4


def test_training_batches_depend_only_on_seed_and_step(dataset: NoteDataset) -> None:
    a, b = (dataset.training_batch(4, 1.0, 0, 7, "cpu") for _ in range(2))
    other = dataset.training_batch(4, 1.0, 0, 8, "cpu")
    assert torch.equal(a.audio, b.audio) and not torch.equal(a.audio, other.audio)
    assert a.audio.shape == (4, 16000)


def test_wav_length_covers_note_and_release(dataset: NoteDataset) -> None:
    note = dataset.splits["train"][0]
    audio = note["audio"]
    assert len(audio) % dataset.synth.hop == 0
    assert audio[-300:].abs().max() == 0
    assert len(audio) >= (note["duration"] + 0.3) * 16000


def test_noncommercial_data_cannot_enter_commercial_checkpoints() -> None:
    clean = Provenance("own", "self_generated_dsp", "project-owned", True)
    nc = Provenance("maestro", "download", "CC BY-NC-SA 4.0", False)
    check_purpose("commercial", [clean])
    check_purpose("research", [clean, nc])
    with pytest.raises(PermissionError, match="maestro"):
        check_purpose("commercial", [clean, nc])


def test_validation_velocity_leaves_training_and_not_the_test_splits(root: Path, dataset: NoteDataset) -> None:
    held = NoteDataset(root, (40,))
    assert 40 not in {n["velocity"] for n in held.splits["train"]}
    assert 40 in {n["velocity"] for n in held.splits["val"]}
    for split in ("test_pitch", "test_velocity"):
        assert [n["file"] for n in held.splits[split]] == [n["file"] for n in dataset.splits[split]]
    assert sum(map(len, held.splits.values())) == sum(map(len, dataset.splits.values()))


def test_full_notes_can_be_limited(dataset: NoteDataset) -> None:
    count = lambda **k: sum(len(b.audio) for b in dataset.full_notes("train", 4, "cpu", **k))
    assert count() == count(most=1000) == len(dataset.splits["train"]) and count(most=3) == 3
