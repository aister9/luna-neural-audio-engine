import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.datasets.synthetic import note_segment
from lnae.dsp import DRUMS, SynthConfig, drum_hit
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.performance.midi import MidiNote, read_midi
from lnae.performance.performer import DrumKit, Performer

SCRIPT = Path(__file__).parents[1] / "scripts" / "play_midi.py"


def midi_file(path: Path, *tracks: bytes, division: int = 100, layout: int = 1) -> Path:
    head = b"MThd" + (6).to_bytes(4, "big") + b"".join(
        x.to_bytes(2, "big") for x in (layout, len(tracks), division))
    path.write_bytes(head + b"".join(
        b"MTrk" + (len(t) + 4).to_bytes(4, "big") + t + b"\x00\xff\x2f\x00" for t in tracks))
    return path


def rounded(notes: list[MidiNote]) -> list[tuple]:
    return [(round(n.start, 6), round(n.duration, 6), n.pitch, n.velocity, n.channel) for n in notes]


def test_midi_tempo_change_running_status_and_tracks(tmp_path: Path) -> None:
    tempo = (b"\x00\xff\x51\x03" + (1_000_000).to_bytes(3, "big")  # 1 s per beat
             + b"\x64\xff\x51\x03" + (500_000).to_bytes(3, "big"))  # 0.5 s per beat after one beat
    melody = (b"\x00\xc0\x05" b"\x00\x90\x3c\x64" b"\x32\x3c\x00"  # running status, off by velocity 0
              b"\x00\x3e\x50" b"\x81\x16\x80\x3e\x40")  # 150 ticks crosses the tempo change
    notes = read_midi(midi_file(tmp_path / "a.mid", tempo, melody))
    assert rounded(notes) == [(0, 0.5, 60, 100, 0), (0.5, 1.0, 62, 80, 0)]


def test_midi_pedal_repeats_and_unreleased_notes(tmp_path: Path) -> None:
    pedal = b"\x00\xb0\x40\x7f" b"\x00\x90\x3c\x64" b"\x0a\x80\x3c\x00" b"\x5a\xb0\x40\x00"
    assert rounded(read_midi(midi_file(tmp_path / "p.mid", pedal))) == [(0, 0.5, 60, 100, 0)]
    # The next note starts before the old one is released on the same tick.
    repeat = b"\x00\x90\x3c\x64" b"\x64\x90\x3c\x50" b"\x00\x80\x3c\x00" b"\x64\x80\x3c\x00"
    assert rounded(read_midi(midi_file(tmp_path / "r.mid", repeat))) == [
        (0, 0.5, 60, 100, 0), (0.5, 0.5, 60, 80, 0)]
    stuck = b"\x00\x90\x3c\x64" b"\x64\x90\x40\x64" b"\x64\x80\x40\x00"
    assert rounded(read_midi(midi_file(tmp_path / "s.mid", stuck)))[0] == (0, 1.0, 60, 100, 0)


def test_midi_rejects_other_files(tmp_path: Path) -> None:
    (tmp_path / "x.mid").write_bytes(b"RIFF" + bytes(40))
    with pytest.raises(ValueError, match="not a Standard MIDI"):
        read_midi(tmp_path / "x.mid")
    with pytest.raises(ValueError, match="only format"):
        read_midi(midi_file(tmp_path / "f2.mid", b"", layout=2))
    broken = midi_file(tmp_path / "t.mid", b"\x00\x90\x3c\x64")
    data = broken.read_bytes()
    broken.write_bytes(data[:-5])
    with pytest.raises(ValueError, match="truncated"):
        read_midi(broken)


@pytest.fixture(scope="module")
def model() -> HarmonicNoiseInstrument:
    config = ModelConfig(kind="mlp", width=16, hidden_layers=2, order=4, max_release=1.0)
    return HarmonicNoiseInstrument(config, SynthConfig(), 0).eval()


def levels(params) -> torch.Tensor:
    return params.harmonics * params.envelope[..., None]


def test_trained_length_is_the_network_output_and_release_shape_is_shared(model) -> None:
    performer = Performer(model)
    segment = note_segment([{"pitch": 60, "velocity": 100, "duration": 3.0}], torch.tensor([0]), 1001)
    with torch.no_grad():
        direct = levels(model.predict(segment))[0]
    fade = (direct[750:] / direct[750].clamp_min(1e-9)).clamp_max(1)
    exact = levels(performer.parameters(60, 100, 3.0))[0]
    assert torch.allclose(exact[:751], direct[:751])
    for duration in (0.1, 0.5, 5.0):
        off = round(duration * 250)
        note = levels(performer.parameters(60, 100, duration))[0]
        assert len(note) == off + 251
        assert torch.allclose(note[off:], note[off] * fade, atol=1e-6)
        held = min(off, 750)
        assert torch.allclose(note[: held + 1], direct[: held + 1])
        assert torch.allclose(note[held : off + 1], direct[held].expand(off - held + 1, -1))


def test_blocks_join_exactly(model, monkeypatch: pytest.MonkeyPatch) -> None:
    import lnae.performance.performer as module
    performer = Performer(model)
    whole = performer.play(60, 100, 1.0)
    monkeypatch.setattr(module, "BLOCK_FRAMES", 130)
    assert torch.allclose(performer.play(60, 100, 1.0), whole, atol=1e-4)


def test_out_of_range_notes_keep_their_pitch_and_dynamics_scale(model) -> None:
    performer = Performer(model, dynamics=2.0)
    high = performer.parameters(95, 127, 0.2)
    assert float(high.f0[0, 0]) == pytest.approx(440 * 2 ** (26 / 12), rel=1e-5)
    assert float(performer.parameters(60, 64, 0.2).envelope[0, 0]) == pytest.approx((64 / 127) ** 2)


def test_mix_is_the_sum_of_notes_at_their_times(model) -> None:
    performer = Performer(model)
    a, b = MidiNote(0.0, 0.3, 60, 100, 0), MidiNote(0.25, 0.4, 64, 90, 0)
    mix = performer.perform([a, b])
    expected = torch.zeros(round(0.25 * 16000) + round(1.4 * 16000))
    expected[: round(1.3 * 16000)] += performer.play(60, 100, 0.3, seed=0)
    expected[4000:] += performer.play(64, 90, 0.4, seed=1)
    assert torch.allclose(mix, expected)


def test_play_midi_script(model, tmp_path: Path) -> None:
    from dataclasses import asdict

    from lnae.training.trainer import TrainConfig
    torch.save({"model": model.state_dict(), "config": asdict(TrainConfig(model=model.config)),
                "synth": asdict(model.synth)}, tmp_path / "m.pt")
    song = midi_file(tmp_path / "song.mid", b"\x00\x90\x3c\x64" b"\x64\x80\x3c\x00" b"\x00\x99\x24\x64" b"\x64\x89\x24\x00")
    done = subprocess.run([sys.executable, str(SCRIPT), str(song), "--instrument", str(tmp_path / "m.pt"),
                           "--out", str(tmp_path / "song.wav"), "--device", "cpu"],
                          check=True, capture_output=True, text=True)
    audio, rate = read_wav(tmp_path / "song.wav", channels=2)
    assert "1 notes, 1 drum hits" in done.stdout and rate == 16000 and audio.shape[1] >= 24000
    assert audio.abs().max() > 0


def test_decaying_instrument_keeps_dying_away_after_the_trained_length(model) -> None:
    frozen, dying = (levels(Performer(model, decays=d).parameters(60, 100, 5.0))[0] for d in (False, True))
    assert torch.allclose(frozen[:751], dying[:751])
    total = dying.norm(dim=1)
    trained = float((total[750] / total[500]).clamp_max(1))
    assert float(total[1000] / total[750]) == pytest.approx(trained, rel=1e-3)


@pytest.mark.parametrize("name", DRUMS)
def test_drums_are_finite_end_silently_and_follow_velocity(name: str) -> None:
    loud, soft = (drum_hit(DRUMS[name], v, 16000, seed=3) for v in (127, 40))
    assert loud.isfinite().all() and loud.abs().max() <= 1.2 and loud[-1] == 0
    assert loud.square().mean() > 20 * soft.square().mean()
    assert torch.equal(loud, drum_hit(DRUMS[name], 127, 16000, seed=3))


def test_kit_maps_unknown_notes_and_closes_the_open_hat() -> None:
    kit = DrumKit(16000)
    assert torch.equal(kit.perform([MidiNote(0, 0.1, 35, 90, 9)]), kit.perform([MidiNote(0, 0.1, 36, 90, 9)]))
    assert kit.perform([MidiNote(0, 0.1, 90, 90, 9)]).shape == (2, 0)
    hat, rest = MidiNote(0, 0.1, 46, 90, 9), MidiNote(0.2, 0.1, 42, 1, 9)
    alone, closed = kit.perform([hat]), kit.perform([hat, rest])
    after = slice(round(0.22 * 16000), round(0.3 * 16000))
    assert alone[:, after].abs().max() > 0.005
    assert closed[:, after].abs().max() < 0.05 * alone[:, after].abs().max()
