"""Struck and plucked notes: finding their partials and playing them."""

import math
from pathlib import Path

import pytest
import torch

from lnae.composition.score import parse_score, score_notes
from lnae.datasets.modes import EDGES, TIMES, band_powers, find_partials, strongest
from lnae.dsp.struck import Struck, choose, load_struck, struck_note
from lnae.performance.midi import MidiNote
from lnae.performance.performer import StruckPlayer

RATE = 44100
WEIGHTS = Path(__file__).parents[1] / "weights"


def test_partials_of_a_known_sound_are_found_even_when_they_beat() -> None:
    time = torch.arange(3 * RATE, dtype=torch.float64) / RATE
    known = [(440.0, 1.5, 0.3), (440.9, 0.6, 0.1), (1333.0, 4.0, 0.2), (5210.0, 9.0, 0.05)]  # Hz, decay, level
    audio = sum(a * torch.exp(-d * time) * torch.cos(2 * math.pi * f * time + f) for f, d, a in known).expand(2, -1)
    audio = audio + 1e-5 * torch.randn(2, len(time), generator=torch.Generator().manual_seed(0))
    s, a = strongest(*find_partials(audio, RATE), 4)
    found = sorted(zip((s.imag / (2 * math.pi)).tolist(), (-s.real).tolist(), a[0].abs().tolist()))
    for (f, d, level), (f2, d2, level2) in zip(known, found):
        assert f2 == pytest.approx(f, abs=0.02) and d2 == pytest.approx(d, rel=0.05) and level2 == pytest.approx(level, rel=0.05)


def test_band_powers_put_energy_where_it_is() -> None:
    tone = 0.5 * torch.sin(2 * math.pi * 1150 * torch.arange(5 * RATE) / RATE).expand(2, -1)
    power = band_powers(tone, RATE)
    band = next(i for i, (low, high) in enumerate(zip(EDGES, EDGES[1:])) if low <= 1150 < high)
    assert power.shape == (2, len(EDGES) - 1, len(TIMES))
    assert float(power[0, band, 5]) == pytest.approx(0.125, rel=0.02)
    assert power[0, band + 3].max() < 1e-4


def bell(**changes) -> Struck:
    """One partial at 440 Hz, recorded at two strengths, without noise."""
    flat = {"onset": torch.ones(2, len(EDGES) - 1, len(TIMES)), "noise": torch.zeros(2, 2, len(EDGES) - 1, len(TIMES)),
            "level": torch.stack([torch.full((len(EDGES) - 1,), x) for x in (-40.0, -20.0)])}
    values = {"pitch": torch.tensor([69.0, 69.0]), "velocity": torch.tensor([40.0, 110.0]), "cents": torch.zeros(2),
              "seconds": torch.tensor([4.0, 4.0]), "first": torch.tensor([0, 1, 2]),
              "partials": torch.tensor([[440.0, 0.5, 0.0, 0.01, 0.0, 0.01], [440.0, 0.5, 0.0, 0.1, 0.0, 0.1]]), **flat,
              "edges": torch.tensor(EDGES), "times": torch.tensor(TIMES), "low": 60.0, "high": 80.0, "provenance": {}}
    return Struck(**{**values, **changes})


def pitch_of(audio: torch.Tensor) -> float:
    size = 2**19
    return float(torch.fft.rfft(audio[0], size).abs().argmax()) * RATE / size


def test_a_note_is_retuned_damped_and_louder_when_struck_harder() -> None:
    model = bell()
    assert pitch_of(struck_note(model, 71, 90, 2, RATE)) == pytest.approx(440 * 2 ** (2 / 12), abs=0.3)
    level = [float(20 * struck_note(model, 69, v, 1, RATE)[:, :RATE].square().mean().sqrt().log10()) for v in (20, 40, 75, 110, 127)]
    assert all(b > a + 1 for a, b in zip(level, level[1:]))
    assert level[2] == pytest.approx((level[1] + level[3]) / 2, abs=1.5)
    short = struck_note(model, 69, 90, 0.5, RATE, damping=0.2)
    assert short.shape[1] < 0.8 * RATE and struck_note(model, 69, 90, 0.5, RATE).shape[1] == 4 * RATE


def test_a_note_out_of_tune_in_the_recording_is_put_right() -> None:
    sharp = bell(cents=torch.tensor([40.0, 40.0]), partials=bell().partials * torch.tensor([2 ** (40 / 1200), 1, 1, 1, 1, 1]))
    assert 1200 * math.log2(pitch_of(struck_note(sharp, 69, 100, 2, RATE)) / 440) == pytest.approx(10, abs=1)


@pytest.mark.parametrize("name", ["piano", "harp", "marimba", "xylophone", "glockenspiel", "vibraphone", "steelguitar", "cleanguitar", "fingerbass", "pickbass"])
def test_published_instruments_play_over_their_range(name: str) -> None:
    player = StruckPlayer(WEIGHTS / f"{name}.pt", RATE, damping=0.2)
    assert player.provenance.commercial_use and player.provenance.license == "CC0 1.0"
    assert (WEIGHTS / f"{name}.pt").stat().st_size < 700_000  # parameters, not recordings
    for pitch in range(int(player.model.low), int(player.model.high) + 1, 5):
        audio = player.perform([MidiNote(0.1, 0.5, pitch, 90, 0)])
        assert audio.isfinite().all() and 0.001 < audio.abs().max() < 1.0, pitch
        assert audio[:, : round(0.099 * RATE)].abs().max() == 0


def test_a_key_struck_again_ends_its_old_sound() -> None:
    player = StruckPlayer(WEIGHTS / "harp.pt", RATE)  # rings by itself
    twice = player.perform([MidiNote(0, 0.2, 60, 100, 0), MidiNote(1, 0.2, 60, 1, 0)])
    once = player.perform([MidiNote(0, 0.2, 60, 100, 0)])
    after = slice(round(1.5 * RATE), 2 * RATE)
    assert twice[:, after].square().mean() < 0.05 * once[:, after].square().mean()


def test_the_pedal_holds_notes_until_it_changes() -> None:
    text = 'tempo: 60\nbeats_per_bar: 4\nhumanize: 0\nparts: {{p: {{instrument: piano{}}}}}\nsections: {{A: {{bars: 2, p: "C4:1 E4:1 r:2 | G4:4"}}}}\nform: [A]'
    held = score_notes(parse_score(text.format(", pedal: 4")))["p"]
    assert [round(n.start + n.duration, 2) for n in held] == [3.98, 3.98, 7.98]
    assert [round(n.duration, 2) for n in score_notes(parse_score(text.format("")))["p"]] == [0.95, 0.95, 3.8]


def test_repeated_notes_use_several_takes_and_a_mute_shortens_them() -> None:
    model = StruckPlayer(WEIGHTS / "cleanguitar.pt", RATE).model
    assert len({choose(model, 45, 105, take)[0] for take in range(8)}) == 4

    def late(mute: float) -> float:
        audio = struck_note(model, 45, 105, 1, RATE, mute=mute)
        return float(audio[:, RATE // 2 : RATE].square().mean() / audio[:, : RATE // 10].square().mean())

    assert late(0.6) < 0.02 * late(0.0)


@pytest.mark.parametrize("name", ["fingerbass", "steelguitar", "cleanguitar", "vibraphone"])
def test_published_instruments_are_in_tune(name: str) -> None:
    model = StruckPlayer(WEIGHTS / f"{name}.pt", RATE).model
    for pitch in range(int(model.low) + 2, int(model.high) - 1, 4):
        audio = struck_note(model, pitch, 100, 3, RATE)[0, 4000:]
        power = torch.fft.rfft(audio * torch.hann_window(len(audio)), 2**19).abs()
        hertz = 440 * 2 ** ((pitch - 69) / 12)
        near = lambda k: slice(int(k * hertz * 0.96 * 2**19 / RATE), int(k * hertz * 1.04 * 2**19 / RATE) + 1)
        k = 1 if name == "vibraphone" else max((1, 2, 3), key=lambda k: float(power[near(k)].max()))
        found = (near(k).start + int(power[near(k)].argmax())) * RATE / 2**19 / k
        assert abs(1200 * math.log2(found / hertz)) < 20, pitch


@pytest.mark.parametrize("name", ["spiccato44", "pizzicato44"])
def test_repeated_strokes_of_a_section_borrow_from_neighbours(name: str) -> None:
    model = load_struck(WEIGHTS / f"{name}.pt")
    assert model.near == 3 and len(model.times) > len(TIMES)
    taken = {choose(model, 71, 110, take)[0] for take in range(12)}  # recorded at 69, 72 and others
    assert len(taken) >= 4 and all(abs(float(model.pitch[i]) - 71) <= 3 and float(model.velocity[i]) == 115 for i in taken)
    alone = {choose(load_struck(WEIGHTS / "harp.pt"), 60, 85, take)[0] for take in range(12)}
    assert len(alone) == 1


def test_a_short_stroke_rises_like_a_bow_and_is_wide() -> None:
    model = load_struck(WEIGHTS / "spiccato44.pt")
    audio = struck_note(model, 76, 110, 1, RATE)
    level = [float(audio[:, round(a * RATE) : round(b * RATE)].square().mean().sqrt()) for a, b in ((0, 0.01), (0.09, 0.13), (0.5, 0.6))]
    assert level[1] > 3 * level[0] and level[1] > 5 * level[2]
    assert float(torch.corrcoef(audio)[0, 1]) < 0.9  # the players sit apart
    assert not torch.equal(audio, struck_note(model, 76, 110, 1, RATE, seed=1)[:, : audio.shape[1]])


def test_a_section_does_not_start_with_a_click() -> None:
    audio = struck_note(load_struck(WEIGHTS / "pizzicato44.pt"), 40, 110, 1, RATE)
    assert float(audio[:, 0].abs().max()) == 0 and float(audio[:, :20].abs().max()) < 0.1 * float(audio.abs().max())
