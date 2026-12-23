import dataclasses
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import write_wav
from lnae.datasets.analysis import analyse_note
from lnae.datasets.recorded import RecordedConfig, RecordedDataset, load_dataset, prepare
from lnae.datasets.synthetic import SyntheticInstrument, note_segment
from lnae.dsp import SynthConfig, nyquist_mask, synthesize, white_noise
from lnae.models.instrument import ModelConfig
from lnae.training.losses import harmonic_loss, noise_loss
from lnae.training.metrics import oracle
from lnae.training.trainer import TrainConfig, train

SYNTH = SynthConfig()


def play(pitch: float, velocity: float = 96, seconds: float = 1.0, track: torch.Tensor | None = None):
    """A synthetic note whose parameters are known, as [T] audio and its SynthParams."""
    note = {"pitch": pitch, "velocity": velocity, "duration": seconds - 0.4}
    segment = note_segment([note], torch.tensor([0]), round(seconds * 250) + 1)
    params = SyntheticInstrument().parameters(segment, SYNTH)
    if track is not None:
        params = dataclasses.replace(params, f0=track[None])
    noise = white_noise(1, (segment.n_frames - 1) * 64, torch.Generator().manual_seed(1))
    return synthesize(params, noise, SYNTH)[0][0], params


@pytest.mark.parametrize("pitch", [48, 60, 83])
def test_analysis_recovers_known_parameters(pitch: int) -> None:
    audio, truth = play(pitch)
    f0 = float(truth.f0[0, 0])
    result = analyse_note(audio, f0 * 2 ** (20 / 1200), SYNTH)  # start 20 cents off
    assert abs(result.f0 / f0 - 1) < 2e-4  # 0.35 cents
    true = (truth.harmonics * truth.envelope[..., None] * nyquist_mask(truth.f0, 64, 16000))[0]
    strong = result.reliable & (true > 0.01)
    assert strong.any()
    assert (20 * (result.amplitudes[strong] / true[strong]).log10()).abs().mean() < 0.3
    level, estimate = (x.square().sum(1).sqrt() for x in (true, result.amplitudes))
    assert (level - estimate).abs().mean() < 0.01 * level.max()


def test_unreliable_harmonics_are_flagged() -> None:
    noise = white_noise(1, 16000, torch.Generator().manual_seed(0))[0] * 0.1
    tone = 0.3 * torch.sin(2 * torch.pi * 250 * torch.arange(16000) / 16000)
    reliable = analyse_note(tone + noise, 250.0, SYNTH).reliable[25:-25]
    assert reliable[:, 0].all()
    assert reliable[:, 1:31].float().mean() < 0.05


def test_pitch_track_follows_vibrato() -> None:
    time = torch.arange(251) / 250
    track = 262 * 2 ** (30 * torch.sin(2 * torch.pi * 3 * time) / 1200)
    result = analyse_note(play(60, track=track)[0], 262.0, SYNTH)
    error = 1200 * torch.log2(result.track / track)[10:140]
    assert error.abs().mean() < 4 and result.wobble_cents > 10


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    root = tmp_path_factory.mktemp("nsynth")
    (root / "valid").mkdir()
    for pitch in (60, 61, 62, 63):
        for velocity in (50, 75, 100):
            sounding = 59 if (pitch, velocity) == (60, 50) else pitch  # one mislabelled note
            audio, _ = play(sounding, velocity)
            write_wav(root / "valid" / f"reed_test_000-{pitch:03d}-{velocity:03d}.wav", audio, 16000)
    config = RecordedConfig("reed_test_000", str(root), SYNTH, val_pitches=(63,), test_pitches=(61,))
    return root / "out.pt", prepare(config, root / "out.pt", "cpu")


def test_prepare_splits_without_leaks_and_rejects_wrong_pitch(prepared: tuple[Path, list[str]]) -> None:
    path, rejected = prepared
    assert len(rejected) == 1 and "060-050" in rejected[0]
    dataset = RecordedDataset(path)
    pairs = {s: {(n["pitch"], n["velocity"]) for n in notes} for s, notes in dataset.splits.items()}
    assert pairs["test_pitch"] == {(61, 50), (61, 75), (61, 100)}
    assert pairs["test_velocity"] == {(60, 75), (62, 75), (63, 75)}
    assert pairs["val"] == {(63, 50), (63, 100)}
    assert pairs["train"] == {(60, 100), (62, 50), (62, 100)}
    assert not dataset.provenance.commercial_use


def test_recording_cannot_train_a_commercial_checkpoint(prepared, tmp_path: Path) -> None:
    config = TrainConfig(data=str(prepared[0]), purpose="commercial", steps=1)
    with pytest.raises(PermissionError):
        train(config, load_dataset(config.data), tmp_path, "cpu")


def test_recorded_batches_line_up_and_train(prepared, tmp_path: Path) -> None:
    dataset = load_dataset(str(prepared[0]))
    sizes = (1024, 512)
    batches = dataset.full_notes("val", 2, "cpu")
    scores = oracle(dataset, batches, sizes)
    assert scores["harmonic_db"] == 0 and scores["energy_distance"] < 0.3
    batch = dataset.training_batch(2, 0.24, 0, 3, "cpu")
    assert batch.audio.shape == (2, 3840) and batch.target.f0.shape == (2, 61)
    assert torch.equal(batch.segment.f0(), batch.target.f0)
    config = TrainConfig(model=ModelConfig(kind="mlp", width=8, hidden_layers=2, order=4), steps=60,
                         val_every=20, segment_seconds=0.5, learning_rate=3e-3, fft_sizes=sizes,
                         spectral_loss="energy_distance")
    history = train(config, dataset, tmp_path, "cpu")["history"]
    assert history[-1]["val_energy_distance"] < history[0]["val_energy_distance"]


def test_harmonic_loss_ignores_unreliable_targets() -> None:
    _, truth = play(60)
    wrong = dataclasses.replace(truth, harmonics=truth.harmonics * 3)
    trust = torch.zeros_like(truth.harmonics, dtype=torch.bool)
    assert harmonic_loss(wrong, truth, SYNTH) > 0.1
    assert harmonic_loss(wrong, truth, SYNTH, trust) == 0


def test_noise_loss_is_lowest_at_the_target_and_skips_silence() -> None:
    _, truth = play(60)
    quiet = dataclasses.replace(truth, noise=truth.noise / 2)
    assert noise_loss(truth, truth) == 0 and noise_loss(quiet, truth) > 0.1
    silent = dataclasses.replace(truth, envelope=torch.zeros_like(truth.envelope))
    assert noise_loss(quiet, silent) == 0


def test_all_notes_trains_on_every_split_and_must_match_the_config(prepared, tmp_path: Path) -> None:
    dataset = load_dataset(str(prepared[0]), all_notes=True)
    assert len(dataset.splits["train"]) == 11 and len(dataset.splits["val"]) == 2
    config = TrainConfig(model=ModelConfig(kind="fourier_kan", width=8, hidden_layers=2, order=2), steps=2,
                         val_every=2, segment_seconds=0.5, fft_sizes=(1024, 512), noise_weight=1.0)
    with pytest.raises(ValueError, match="all_notes"):
        train(config, dataset, tmp_path, "cpu")
    summary = train(dataclasses.replace(config, all_notes=True), dataset, tmp_path, "cpu")
    assert summary["history"][-1]["noise"] > 0
