import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.datasets.synthetic import DatasetConfig, NoteDataset, generate_dataset
from lnae.dsp import white_noise
from lnae.models import MODEL_KINDS
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.training.losses import multi_resolution_stft_loss
from lnae.training.metrics import evaluate, oracle
from lnae.training.trainer import TrainConfig, load_instrument, train

TINY = ModelConfig(width=8, hidden_layers=2, order=4)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> NoteDataset:
    root = tmp_path_factory.mktemp("data")
    generate_dataset(DatasetConfig(
        root=str(root), pitch_low=60, n_pitches=3, velocities=(40, 80, 120), durations=(0.5,),
        test_pitches=(61,), test_velocities=(80,), val_fraction=0.25), "cpu")
    return NoteDataset(root)


def test_stft_loss_is_zero_for_identical_and_ordered() -> None:
    x = torch.sin(torch.arange(16000) * 0.2).unsqueeze(0) * 0.3
    assert multi_resolution_stft_loss(x, x) == 0
    assert multi_resolution_stft_loss(x * 0.9, x) < multi_resolution_stft_loss(x * 0.5, x)


def test_stft_loss_gradient_is_finite_at_silence() -> None:
    x = torch.zeros(1, 4096, requires_grad=True)
    multi_resolution_stft_loss(x, torch.zeros(1, 4096)).backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_all_parameters_receive_gradients(dataset: NoteDataset, kind: str) -> None:
    model = HarmonicNoiseInstrument(dataclasses.replace(TINY, kind=kind), dataset.synth, 0)
    batch = dataset.training_batch(2, 0.5, 0, 0, "cpu")
    noise = white_noise(*batch.audio.shape, torch.Generator().manual_seed(0))
    multi_resolution_stft_loss(model(batch.segment, noise), batch.audio).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
        assert parameter.grad.abs().sum() > 0


def test_harmonics_above_nyquist_are_masked(dataset: NoteDataset) -> None:
    model = HarmonicNoiseInstrument(TINY, dataset.synth, 0)
    segment = dataset.training_batch(4, 0.5, 0, 0, "cpu").segment
    params = model.predict(segment)
    k = torch.arange(1, 65)
    assert (params.harmonics[params.f0.unsqueeze(-1) * k >= 8000] == 0).all()


def test_oracle_has_zero_parameter_error(dataset: NoteDataset) -> None:
    scores = oracle(dataset, dataset.full_notes("val", 2, "cpu"))
    assert scores["harmonic_db"] == scores["noise_db"] == scores["envelope_mae"] == 0
    assert 0 < scores["mrstft"] < 1


def test_training_improves_and_checkpoint_stands_alone(dataset: NoteDataset, tmp_path: Path) -> None:
    config = TrainConfig(model=TINY, steps=60, val_every=20, segment_seconds=0.5, learning_rate=3e-3)
    history = train(config, dataset, tmp_path, "cpu")["history"]
    assert history[-1]["val_mrstft"] < history[0]["val_mrstft"]
    model, state = load_instrument(tmp_path / "best.pt")
    assert state["provenance"]["license"] == "project-owned"
    batches = dataset.full_notes("val", 8, "cpu")
    score = evaluate(lambda b: model.predict(b.segment), batches, dataset.synth)["mrstft"]
    assert score == pytest.approx(state["best_val"], rel=1e-5)


def test_resume_is_bit_identical(dataset: NoteDataset, tmp_path: Path) -> None:
    config = TrainConfig(model=TINY, steps=12, val_every=6, segment_seconds=0.5)
    train(config, dataset, tmp_path / "whole", "cpu")
    train(dataclasses.replace(config, steps=6), dataset, tmp_path / "split", "cpu")
    train(config, dataset, tmp_path / "split", "cpu", resume=True)
    a, b = (load_instrument(tmp_path / d / "last.pt")[0].state_dict() for d in ("whole", "split"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="cannot resume"):
        train(dataclasses.replace(config, batch_size=2), dataset, tmp_path / "split", "cpu", resume=True)


def test_early_stopping(dataset: NoteDataset, tmp_path: Path) -> None:
    config = TrainConfig(model=TINY, steps=50, val_every=1, patience=2, segment_seconds=0.5, learning_rate=0.0)
    result = train(config, dataset, tmp_path, "cpu")
    assert result["early_stopped"] and result["steps"] == 3


def test_render_script_plays_a_checkpoint(dataset: NoteDataset, tmp_path: Path) -> None:
    train(TrainConfig(model=TINY, steps=2, segment_seconds=0.5), dataset, tmp_path, "cpu")
    out = tmp_path / "note.wav"
    script = Path(__file__).parents[1] / "scripts" / "render.py"
    subprocess.run(
        [sys.executable, str(script), str(tmp_path / "best.pt"), "--duration", "0.5", "--out", str(out)],
        check=True,
    )
    audio, rate = read_wav(out)
    assert rate == 16000 and len(audio) == round((0.5 + 0.4) * 16000) and audio.abs().max() > 0
