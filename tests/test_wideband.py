"""44.1 kHz: moving pitch, cutting sung phrases, and vowel inputs."""

import wave
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_pcm
from lnae.datasets.vsco import label
from lnae.datasets.analysis import MovingAnalyser, track_pitch
from lnae.datasets.recorded import RecordedDataset
from lnae.datasets.synthetic import note_segment
from lnae.datasets.wideband import NEVER, WIDEBAND, _save, even_out, lonely, one_per_pitch, sung_notes, to_target
from lnae.datasets.provenance import Provenance
from lnae.dsp import SynthConfig, SynthParams, synthesize, white_noise
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig


def tone(track: torch.Tensor, envelope: torch.Tensor | None = None) -> tuple[torch.Tensor, SynthParams]:
    k = torch.arange(1, 129)
    hertz = track[:, None] * k
    harmonics = 0.2 / k**1.2 * (1 + 2 * torch.exp(-(((hertz - 1100) / 300) ** 2))) * (hertz < 22050)
    envelope = torch.ones(len(track)) if envelope is None else envelope
    params = SynthParams(track[None], harmonics[None], envelope[None], torch.full((1, len(track), 65), 0.003))
    noise = white_noise(1, (len(track) - 1) * WIDEBAND.hop, torch.Generator().manual_seed(0))
    return synthesize(params, noise, WIDEBAND)[0][0], params


def test_vibrato_is_analysed_correctly() -> None:
    time = torch.arange(253) / 252
    track = 440 * 2 ** (50 * torch.sin(2 * torch.pi * 5.5 * time) / 1200)
    audio, truth = tone(track)
    rough, periodic = track_pitch(audio, WIDEBAND, 150, 1100)
    middle = slice(25, -25)
    assert (periodic[middle] > 0.9).all()
    result = MovingAnalyser(WIDEBAND)(audio, rough)
    assert (1200 * torch.log2(result.track / track))[middle].abs().mean() < 2
    trusted = (result.reliable & (truth.harmonics[0] > 1e-4))[middle]
    error = 20 * torch.log10(result.amplitudes[middle][trusted] / truth.harmonics[0][middle][trusted])
    assert trusted[:, :20].float().mean() > 0.95 and error.abs().mean() < 0.6
    noise = 20 * torch.log10(result.noise[middle][:, 2:40] / 0.003)
    assert noise.abs().mean() < 4  # it was 10 dB before the pitch was straightened


def test_sung_phrase_is_cut_into_notes() -> None:
    plan = [(60, 0.9), (62, 0.9), (64, 1.2), (None, 0.4), (67, 1.5), (None, 0.5)]
    midi, loud, last = [], [], 60
    for pitch, seconds in plan:
        last = pitch or last
        midi += [float(last)] * round(seconds * 252)
        loud += [float(pitch is not None)] * round(seconds * 252)
    audio, _ = tone(440 * 2 ** ((torch.tensor(midi) - 69) / 12), torch.tensor(loud))
    found = sung_notes(audio, WIDEBAND, 100, 1100)
    assert [round(n[4]) for n in found] == [60, 62, 64, 67]
    assert [n[2] for n in found] == [True, False, False, True]  # true onsets
    assert [n[3] for n in found] == [False, False, True, True]  # true endings


def test_offset_and_vowel_reach_the_network(tmp_path) -> None:
    audio, truth = tone(torch.full((127,), 440.0))
    envelope, harmonics, noise = to_target(truth.harmonics[0], truth.noise[0])
    note = {"file": "x", "pitch": 69.2, "velocity": 80.0, "duration": NEVER, "split": "train", "offset": 126,
            "extra": [0.0, 1.0], "audio": audio, "f0": truth.f0[0], "envelope": envelope, "harmonics": harmonics,
            "noise": noise, "reliable": torch.ones_like(harmonics, dtype=torch.bool)}
    _save([note, {**note, "extra": [1.0, 0.0]}], tmp_path / "x.pt", Provenance("x", "x", "x", False))
    dataset = RecordedDataset(tmp_path / "x.pt")
    batch = dataset.training_batch(4, 0.25, 0, 0, "cpu", onset_fraction=1.0)
    controls = batch.segment.controls(252, 1.0)
    assert controls.shape == (4, 64, 6) and (controls[:, 0, 0] == 0.5).all()  # not an onset
    assert (controls[..., 3] == 0).all() and (controls[..., 4:].sum(-1) == 1).all()
    model = HarmonicNoiseInstrument(ModelConfig("fourier_kan", width=8, hidden_layers=1, order=2, n_extra=2),
                                    SynthConfig(44100, 252, 128, 65), 0)
    segments = [note_segment([{**note, "extra": e}], torch.tensor([0]), 10) for e in ([0.0, 1.0], [1.0, 0.0])]
    assert not torch.allclose(*(model.predict(s).harmonics for s in segments))
    with pytest.raises(ValueError, match="extra inputs"):
        from lnae.performance.performer import Performer
        Performer(model)


def test_levels_are_evened_out_by_velocity_only() -> None:
    def note(velocity: float, level: float) -> dict:
        return {"velocity": velocity, **{k: torch.full((3,), level) for k in ("audio", "harmonics", "noise")}}
    notes = [note(127, 0.5), note(127, 0.25), note(63.5, 0.1)]
    even_out(notes)
    first, second, soft = (float(n["audio"][0]) for n in notes)
    assert first == pytest.approx(0.9) and second == pytest.approx(0.45)  # their difference survives
    assert soft * 0.5**2 / first == pytest.approx(0.1 / 0.5)  # Performer's curve restores the level


def test_one_take_per_pitch_prefers_the_highest_string() -> None:
    def row(pitch: str, string: str, take: str) -> dict:
        return {"Pitch ID": pitch, "Dynamics": "mf", "String ID (if applicable)": string, "Instance ID": take,
                "Path": f"{pitch}-{string}-{take}"}
    chosen = one_per_pitch([row("60", "3", "0"), row("60", "2", "1"), row("60", "2", "0"), row("61", "", "1")])
    assert sorted(r["Path"] for r in chosen) == ["60-2-0", "61--1"]


def test_lone_pitches_are_marked() -> None:
    assert lonely([42.3, 47.0, 47.2, 49.0, 76.3]) == [True, False, False, False, True]


def test_vsco_labels_are_an_octave_low_and_24_bit_files_are_read(tmp_path: Path) -> None:
    assert label("VlnEns_Spic_A2_v1_rr2.wav") == (57, 1, 2)
    assert label("BKCtbss_Spic_A#0_v3_rr1.wav") == (34, 3, 1)
    assert label("notes.wav") is None
    with wave.open(str(tmp_path / "x.wav"), "wb") as handle:
        handle.setparams((2, 3, 44100, 0, "NONE", ""))
        handle.writeframes((2**22).to_bytes(3, "little") + (-(2**22)).to_bytes(3, "little", signed=True)
                           + 2 * (2**22).to_bytes(3, "little"))
    audio, rate = read_pcm(tmp_path / "x.wav")
    assert rate == 44100 and torch.allclose(audio, torch.tensor([0.0, 0.5]))
