import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.datasets.synthetic import NoteSegment, note_segment
from lnae.dsp import DRUMS, SynthConfig, drum_hit
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.models.vocal_tract import VocalTract, formants, resonance, throats
from lnae.dsp.measured import measured_hit, timpani_hit
from lnae.performance.midi import MidiNote, read_midi
from lnae.performance.performer import DrumKit, Performer, Singer, Style, breathe, slurs
from lnae.training.repair import noise_repair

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


def one(pitch: float, velocity: float, duration: float) -> MidiNote:
    return MidiNote(0.0, duration, pitch, velocity, 0)


def levels(params) -> torch.Tensor:
    return params.harmonics * params.envelope[..., None]


def test_trained_length_is_the_network_output_and_release_shape_is_shared(model) -> None:
    performer = Performer(model)
    segment = note_segment([{"pitch": 60, "velocity": 100, "duration": 3.0}], torch.tensor([0]), 1001)
    with torch.no_grad():
        direct = levels(model.predict(segment))[0]
    fade = (direct[750:876] / direct[750].clamp_min(1e-9)).clamp_max(1).cummin(0).values  # then it goes to zero
    exact = levels(performer.parameters([one(60, 100, 3.0)]))[0]
    assert torch.allclose(exact[:751], direct[:751])
    for duration in (0.1, 0.5, 5.0):
        off = round(duration * 250)
        note = levels(performer.parameters([one(60, 100, duration)]))[0]
        assert len(note) == off + 251
        assert torch.allclose(note[off : off + 126], note[off] * fade, atol=1e-6)
        held = min(off, 750)
        assert torch.allclose(note[: held + 1], direct[: held + 1])
        assert torch.allclose(note[held : off + 1], direct[held].expand(off - held + 1, -1))


def test_a_released_note_never_comes_back(model) -> None:
    performer = Performer(model, held=1.0)
    learned = performer._learned_note(60, 100)
    after = performer.held + 1
    learned[after:] = learned[performer.held] * torch.linspace(-1, 1, len(learned) - after).abs()[:, None]  # loud again
    params = performer.parameters([MidiNote(0.0, 0.5, 60, 100, 0)])
    levels = torch.cat([params.harmonics[0], params.noise[0]], 1)[round(0.5 * performer.rate) :]
    assert (levels.diff(dim=0) <= 0).all() and levels[-1].max() < 1e-9 < levels[0].max()


def test_blocks_join_exactly(model, monkeypatch: pytest.MonkeyPatch) -> None:
    import lnae.performance.performer as module
    performer = Performer(model)
    whole = performer.play([one(60, 100, 1.0)])
    monkeypatch.setattr(module, "BLOCK_FRAMES", {"cuda": 130, "cpu": 130})
    assert torch.allclose(performer.play([one(60, 100, 1.0)]), whole, atol=1e-4)


def test_out_of_range_notes_keep_their_pitch_and_dynamics_scale(model) -> None:
    performer = Performer(model, dynamics=2.0)
    high = performer.parameters([one(95, 127, 0.2)])
    assert float(high.f0[0, 0]) == pytest.approx(440 * 2 ** (26 / 12), rel=1e-5)
    assert torch.allclose(levels(performer.parameters([one(60, 64, 0.2)])),
                          levels(Performer(model).parameters([one(60, 64, 0.2)])) * (64 / 127) ** 2)


def test_mix_is_the_sum_of_notes_at_their_times(model) -> None:
    performer = Performer(model)
    a, b = MidiNote(0.0, 0.3, 60, 100, 0), MidiNote(0.25, 0.4, 64, 90, 0)
    mix = performer.perform([a, b])
    expected = torch.zeros(round(0.25 * 16000) + round(1.4 * 16000))
    expected[: round(1.3 * 16000)] += performer.play([one(60, 100, 0.3)], seed=0)
    expected[4000:] += performer.play([one(64, 90, 0.4)], seed=1)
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
    frozen, dying = (levels(Performer(model, decays=d).parameters([one(60, 100, 5.0)]))[0] for d in (False, True))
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


def test_slurs_join_only_single_touching_notes() -> None:
    def lengths(*notes: tuple[float, float, int]) -> list[int]:
        return [len(p) for p in slurs([MidiNote(s, d, p, 90, 0) for s, d, p in notes])]

    assert lengths((0, 0.48, 60), (0.5, 0.48, 62), (1.0, 0.9, 64)) == [3]
    assert lengths((0, 0.3, 60), (0.5, 0.48, 62)) == [1, 1]  # a gap
    assert lengths((0, 0.48, 60), (0.5, 0.48, 60)) == [1, 1]  # the same note again
    assert lengths((0, 0.48, 60), (0.5, 0.48, 75)) == [1, 1]  # a wide leap
    assert lengths((0, 0.48, 60), (0, 0.48, 64), (0.5, 0.48, 62), (0.5, 0.48, 65)) == [1] * 4  # chords
    assert lengths((0, 2.0, 48), (0, 0.48, 60), (0.5, 0.48, 62)) == [1, 1, 1]  # over a held note


def test_slurred_phrase_glides_without_a_new_attack(model) -> None:
    performer = Performer(model)
    pair = [MidiNote(0, 0.5, 60, 90, 0), MidiNote(0.5, 0.5, 64, 90, 0)]
    params = performer.parameters(pair)
    cents = 1200 * torch.log2(params.f0[0] / params.f0[0, 0])
    assert len(cents) == 250 + 251
    assert cents[125] == 0 and cents[140] == pytest.approx(400, abs=0.1)
    assert (cents.diff() >= -0.01).all() and cents.diff().max() < 60
    alone = levels(performer.parameters([one(64, 90, 0.5)]))[0]
    assert torch.allclose(levels(params)[0, 150, :20], alone[25 + 30, :20], atol=1e-6)  # 0.12 s further on


def test_vibrato_sets_in_late_and_only_on_long_notes(model) -> None:
    performer, style = Performer(model), Style(vibrato=20)
    def bend(duration: float) -> torch.Tensor:
        f0 = performer.parameters([one(60, 90, duration)], style, 1).f0[0]
        return 1200 * torch.log2(f0 / f0[0])
    long = bend(2.0)
    assert long[:60].abs().max() < 0.01 and 12 < long[250:500].abs().max() < 32  # the depth wanders
    assert bend(0.3).abs().max() < 0.01
    turns = (long[250:500].sign().diff() != 0).sum()
    assert 9 <= turns <= 12  # about 5.3 Hz for one second


def test_drift_has_the_asked_size_and_repeats_with_the_seed(model) -> None:
    performer, style = Performer(model), Style(drift_cents=3, drift_db=1, vary=1)
    note = [one(60, 90, 60.0)]
    params = performer.parameters(note, style, 5)
    cents = 1200 * torch.log2(params.f0[0] / params.f0[0].mean())
    assert 2 < float(cents.std()) < 4
    db = 20 * params.harmonics[0, 1000:15000, 0].log10()
    assert 0.6 < float(db.std()) < 1.4
    assert torch.equal(params.harmonics, performer.parameters(note, style, 5).harmonics)
    assert not torch.equal(params.harmonics, performer.parameters(note, style, 6).harmonics)


def test_harmonics_near_nyquist_fade_instead_of_switching(model) -> None:
    performer = Performer(model)
    pitch = next(p for p in range(60, 84) if any(
        abs(440 * 2 ** ((p - 69) / 12) * k - 8000) < 60 for k in range(1, model.synth.n_harmonics + 1)))
    params = performer.parameters([one(pitch, 90, 2.0)], Style(vibrato=20), 1)
    number = torch.arange(1, model.synth.n_harmonics + 1)
    hertz = params.f0[0, :, None] * number
    assert (params.harmonics[0][hertz >= 8000] == 0).all()
    held = params.harmonics[0, 200:450]
    assert (held.diff(dim=0).abs().amax(0) <= 0.15 * held.amax(0) + 1e-9)[hertz[0] < 8060].all()


def test_ensemble_is_wide_repeatable_and_about_as_loud(model) -> None:
    performer, notes = Performer(model), [one(60, 90, 1.0)]
    choir = performer.ensemble(notes, 8, 3, Style(vibrato=20))
    assert choir.shape[0] == 2 and torch.equal(choir, performer.ensemble(notes, 8, 3, Style(vibrato=20)))
    assert float((choir[0] - choir[1]).abs().max()) > 0.01 * float(choir.abs().max())
    ratio = choir.square().sum() / performer.perform(notes).square().sum()
    assert 0.4 < float(ratio) < 2.5


def test_size_moves_resonances_but_not_pitch(model) -> None:
    performer, note = Performer(model), [one(60, 90, 0.5)]
    plain, small = performer.parameters(note), performer.parameters(note, Style(size=1.1))
    assert torch.equal(plain.f0, small.f0)
    log = plain.harmonics[0, 60].log()
    assert torch.allclose(small.harmonics[0, 60, 10], log[9].exp(), rtol=1e-4)  # 11 / 1.1 = 10th harmonic


@pytest.mark.parametrize("name", ["bassdrum", "taiko", "midtaiko", "hightaiko", "crash", "clang", "gong", "anvil", "orchsnare"])
def test_every_orchestral_hit_differs_and_hard_hits_are_brighter(name: str) -> None:
    alike = torch.corrcoef(torch.stack([drum_hit(DRUMS[name], 110, 44100, seed) for seed in range(6)]))
    assert float((alike.sum() - 6) / 30) < 0.95  # 1.00 for the kick and toms

    if name in ("crash", "orchsnare"):  # as recorded, these gain more in the low middle than at the top
        return

    def centre(x: torch.Tensor) -> float:
        power = torch.fft.rfft(x).abs().square()
        return float((power * torch.arange(len(power))).sum() / power.sum())
    soft, hard = (sum(centre(drum_hit(DRUMS[name], v, 44100, s)) for s in range(4)) for v in (40, 120))
    assert hard > 1.05 * soft


def test_players_differ_in_vibrato_speed(model) -> None:
    note = [one(60, 90, 2.0)]
    slow, fast = (Performer(model).parameters(note, Style(vibrato=30, speed=s)).f0[0] for s in (0.8, 1.2))
    turns = lambda f0: int(((f0[1:] - f0[:-1]).sign().diff() != 0).sum())
    assert turns(fast) > turns(slow)


def test_bow_adds_noise_at_starts_and_swell_peaks_in_the_middle(model) -> None:
    note, performer = [one(60, 90, 1.0)], Performer(model)
    plain, bowed = performer.parameters(note), performer.parameters(note, Style(bow=12))
    more = 20 * torch.log10(bowed.noise[0].norm(dim=1) / plain.noise[0].norm(dim=1))
    assert more[0] == pytest.approx(12, abs=0.1) and more[125] < 0.1
    grown = performer.parameters(note, Style(swell=2)).harmonics[0, :, 0] / plain.harmonics[0, :, 0]
    assert 20 * float(torch.log10(grown[125] / grown[1])) == pytest.approx(2, abs=0.1)


def test_partials_move_on_their_own_and_repeat_with_the_seed(model) -> None:
    performer, note = Performer(model), [one(48, 90, 20.0)]
    plain, alive = performer.parameters(note, seed=3), performer.parameters(note, Style(alive=1.0), 3)
    held = slice(500, 4500)
    db = 20 * (alive.harmonics[0, held, :8] / plain.harmonics[0, held, :8]).log10()
    assert 0.6 < float(db.std(0).mean()) < 1.4
    alike = torch.corrcoef(db.T)
    assert float((alike.sum() - 8) / 56) < 0.2
    assert torch.equal(alive.harmonics, performer.parameters(note, Style(alive=1.0), 3).harmonics)


def test_jitter_has_the_asked_size(model) -> None:
    f0 = Performer(model).parameters([one(60, 90, 30.0)], Style(jitter=1.0), 3).f0[0, :7000]
    assert 0.7 < float((1200 * torch.log2(f0 / f0.mean())).std()) < 1.3


def test_resonances_act_only_when_the_pitch_leaves_its_place(model) -> None:
    performer, note = Performer(model), [one(48, 90, 2.0)]
    plain = performer.parameters(note, Style(glide=0.06), 1)  # not the default style, which skips the fade at the top
    assert torch.allclose(plain.harmonics, performer.parameters(note, Style(body=0.2), 1).harmonics)
    shaken, both = (performer.parameters(note, Style(vibrato=20, body=b), 1).harmonics[0, 250:450, :8] for b in (0.0, 0.2))
    db = 20 * (both / shaken).log10()
    assert 0.3 < float(db.std(0).mean()) < 6


def test_strokes_differ_and_scoops_settle(model) -> None:
    performer, note = Performer(model), [one(48, 90, 1.0)]
    first, second = (performer.parameters(note, Style(stroke=2.0), seed).harmonics[0, :251] for seed in (1, 2))
    assert float((20 * (first[60, :8] / second[60, :8]).log10()).std()) > 0.5
    assert first.square().sum() == pytest.approx(float(second.square().sum()), rel=0.02)  # colour, not loudness
    f0 = performer.parameters(note, Style(scoop=12), 1).f0[0]
    cents = 1200 * torch.log2(f0 / f0[240])
    assert cents[0].abs() > 1 and cents[150:].abs().max() < 0.1


def test_repair_turns_down_only_the_runaway_noise_band(model) -> None:
    rate, bands, frames = model.synth.control_rate, model.synth.n_noise_bands, 2 * model.synth.control_rate + 1
    notes = []
    for pitch in range(50, 70, 2):
        f0 = torch.full((1, frames), 440 * 2 ** ((pitch - 69) / 12))
        segment = NoteSegment(torch.tensor([float(pitch)]), torch.tensor([90.0]), torch.tensor([2.0]),
                              torch.tensor([0]), frames, f0)
        with torch.no_grad():
            made = model.predict(segment)
        noise = made.noise[0] * made.envelope[0, :, None]
        noise[:, 3] *= 0.1  # the network is 20 dB too loud here
        notes.append({"pitch": pitch, "velocity": 90, "duration": 2.0, "f0": f0[0],
                      "envelope": torch.ones(frames), "noise": noise})
    gain = noise_repair(model, notes)
    assert gain.shape[1] == bands and rate > 0
    assert gain[60, 3] == pytest.approx(-20, abs=0.5)
    assert not gain[:, [b for b in range(bands) if b != 3]].any()


def test_singers_breathe_in_time_but_not_together() -> None:
    notes = [MidiNote(4.0 * i, 4.0, 60, 90, 0) for i in range(5)]
    singers = [breathe(notes, 5.0, torch.Generator().manual_seed(s)) for s in range(8)]
    grid = torch.arange(0, 19.9, 0.01)
    singing = torch.zeros(8, len(grid), dtype=torch.bool)
    for i, own in enumerate(singers):
        assert max(n.duration for n in own) <= 6.01
        for n in own:  # legato bridges the 0.05 s by which ends differ, a breath is longer
            singing[i] |= (grid >= n.start) & (grid < n.start + n.duration + 0.06)
    assert singing.sum(0).min() >= 4  # the chord never stops
    assert len({round(n.start + n.duration, 1) for own in singers for n in own}) > 15


def test_timpani_sound_at_the_written_pitch() -> None:
    for pitch in (40, 45, 50, 55):  # from 0.1 to 0.7 s; the recorded drums give 0.3 to 1.0 here as well
        parts = torch.stack([timpani_hit(pitch, 110, 44100, seed)[4410:30870] for seed in range(4)])
        spectrum = torch.fft.rfft(parts * torch.hann_window(parts.shape[1]), 2**18).abs().mean(0)
        unit = 440 * 2 ** ((pitch - 69) / 12) * 2**18 / 44100
        assert spectrum[round(0.98 * unit) : round(1.02 * unit)].max() > 0.2 * spectrum.max()
        assert spectrum[round(1.2 * unit) : round(1.35 * unit)].max() < 0.2 * spectrum.max()


def test_louder_layers_of_measured_drums_are_brighter() -> None:
    def share(v: float) -> float:
        power = torch.stack([torch.fft.rfft(measured_hit("bassdrum", v, 44100, s)).abs().square() for s in range(4)]).mean(0)
        return float(power[torch.fft.rfftfreq(3 * 44100, 1 / 44100) > 500].sum() / power.sum())
    assert share(0.95) > 2 * share(0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures GPU memory")
def test_long_notes_need_little_memory() -> None:
    instrument = HarmonicNoiseInstrument(ModelConfig(kind="mlp", width=16, hidden_layers=2, order=4),
                                         SynthConfig(44100, 252, 128, 65), 0).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    Performer(instrument).ensemble([MidiNote(0.0, 20.0, 40, 100, 0)], 3)
    assert torch.cuda.max_memory_allocated() - before < 420 * 2**20  # 366 in blocks of 4 s; the whole note would take five times that


def test_computed_throats_sing_the_vowels() -> None:
    limits = {"a": ((500, 800), (850, 1250)), "o": ((340, 520), (580, 950)), "u": ((250, 400), (450, 900))}
    for vowel, (first, second) in limits.items():
        found = np.median([formants(resonance(t["area"], t["length"], vowel))[:2] for t in throats()[vowel]], axis=0)
        assert first[0] < found[0] < first[1] and second[0] < found[1] < second[1], vowel


def test_a_computed_singer_plays_any_note() -> None:
    for women, pitch in ((False, 40), (True, 84)):
        singer = Singer(VocalTract("u", women, 3), place=-1.0, held=2.5, dynamics=2.0)
        notes = [MidiNote(0.0, 1.0, pitch, 100, 0)]
        loud = singer.perform(notes)
        assert loud.isfinite().all() and 0.001 < float(loud.abs().max()) < 1
        spectrum = torch.fft.rfft(loud[11025:33075] * torch.hann_window(22050)).abs()
        f0 = 440 * 2 ** ((pitch - 69) / 12)
        partial = float(spectrum[100:].argmax() + 100) * 2 / f0 if women else 1.0
        assert abs(partial - round(partial)) < 0.03
        left, right = singer.ensemble(notes, 1, 5, Style(vibrato=20, body=1.0, breath=5.0))
        assert float(left.abs().max()) > 5 * float(right.abs().max())


def test_quick_soft_notes_rise_like_loud_ones_and_then_sound_as_learned(model) -> None:
    performer = Performer(model)
    frames = performer.held + performer.release + 1
    count = performer.synth.n_harmonics
    for velocity, seconds in ((50, 0.4), (115, 0.05)):  # a soft note that swells in slowly
        rise = (torch.arange(frames) / (seconds * performer.rate)).clamp_max(1)[:, None]
        performer._learned[60, velocity] = 0.1 * rise.expand(frames, count + performer.synth.n_noise_bands)

    def level(quick: float, velocity: int = 50):
        power = performer.parameters([one(60, velocity, 1.5)], Style(quick=quick)).harmonics[0].square().sum(1)
        return power / power[performer.rate]

    at = round(0.06 * performer.rate)
    assert level(0.0)[at] < 0.05 and level(1.0)[at] > 0.5
    assert level(0.0)[at] < level(0.5)[at] < level(1.0)[at]
    assert torch.allclose(level(1.0)[performer.rate :][:50], level(0.0)[performer.rate :][:50], atol=1e-3)
    assert torch.allclose(level(1.0, 115), level(0.0, 115), atol=1e-4)
