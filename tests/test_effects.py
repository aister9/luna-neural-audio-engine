"""Synthesisers, effects and the parts of the score that control them."""

import math
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from lnae.composition.score import ScoreError, parse_score, review, score_notes
from lnae.composition.studio import SAMPLE_RATE, Studio
from lnae.dsp.effects import Effects, apply_effects, compressor_gain, ducking, follow, gate
from lnae.dsp.synths import PATCHES, synth_tone
from lnae.dsp.textures import TEXTURES, texture

ROOT = Path(__file__).parents[1]
RATE = 44100
SCORE = """
tempo: 120
humanize: 0
swing: {eighths: 1}
parts:
  beat: {instrument: dancedrums}
  lead: {instrument: sawlead, duck: beat, duck_db: 20, delay: [0.75, 0.3], reverb: 0}
sections:
  A: {bars: 1, lead: "C5:0.5 D5:0.5 C5:1/3 D5:1/3 E5:1/3 r:2", tempo: [120, 60]}
  B: {bars: 2, beat: "kick:1 kick:1 kick:1 kick:1 | r:4", lead: "C5:4~ | C5:4", tempo: 60, auto: {lead: {volume: [1, 0], cutoff: [200, 12800]}}}
form: [A, B]
"""


def sine(hertz: float, seconds: float = 1.0, level: float = 0.5) -> torch.Tensor:
    return level * torch.sin(2 * math.pi * hertz * torch.arange(round(seconds * RATE)) / RATE)


def level(audio: torch.Tensor) -> float:
    return 20 * math.log10(float(audio.square().mean().sqrt()) + 1e-12)


def strength(audio: torch.Tensor, hertz: float) -> float:
    """dB of one frequency."""
    time = torch.arange(len(audio), dtype=torch.float64) / RATE
    window = torch.hann_window(len(audio), dtype=torch.float64)
    return 20 * math.log10(abs(complex((audio * window * torch.exp(-2j * math.pi * hertz * time)).sum())) / float(window.sum()) + 1e-12)


@pytest.mark.parametrize("name", PATCHES)
def test_synths_are_finite_repeatable_and_end_silently(name: str) -> None:
    pitch = PATCHES[name].low + 12
    audio = synth_tone(name, [(0.0, pitch)], 0.4, 100, RATE, seed=1)
    assert audio.shape[0] == 2 and audio.isfinite().all() and 0.05 < audio.abs().max() < 2.5
    assert audio[:, -1].abs().max() < 1e-3 and audio[:, 0].abs().max() < 0.05
    assert torch.equal(audio, synth_tone(name, [(0.0, pitch)], 0.4, 100, RATE, seed=1))
    assert level(synth_tone(name, [(0.0, pitch)], 0.4, 50, RATE, seed=1)) < level(audio) - 3


@pytest.mark.parametrize("name", ["chiplead", "sawlead", "subbass", "synthkeys"])
def test_synths_sound_at_the_written_pitch(name: str) -> None:
    pitch = 48
    audio = synth_tone(name, [(0.0, pitch)], 1.0, 100, RATE)[:, 4000:40000].sum(0)
    spectrum = torch.fft.rfft(audio * torch.hann_window(len(audio)), 2**18).abs()
    hertz = 440 * 2 ** ((pitch - 69) / 12)
    near = spectrum[round(0.8 * hertz * 2**18 / RATE) : round(1.25 * hertz * 2**18 / RATE)]
    found = (int(near.argmax()) + round(0.8 * hertz * 2**18 / RATE)) * RATE / 2**18
    assert abs(1200 * math.log2(found / hertz)) < 10


def test_high_saw_does_not_fold_back() -> None:
    hertz = 440 * 2 ** (27 / 12)
    audio = synth_tone("chiplead", [(0.0, 96)], 1.0, 110, RATE)[0, 8000:40768]
    power = torch.fft.rfft(audio * torch.hann_window(len(audio))).abs().square()
    place = torch.fft.rfftfreq(len(audio), 1 / RATE) / hertz
    near = ((place - place.round()).abs() * hertz < 12) & (place > 0.5)
    assert 10 * math.log10(float(power[~near].sum() / power[near].sum())) < -40


def test_a_plain_part_is_not_touched() -> None:
    audio = sine(440)
    assert apply_effects(audio, Effects(), RATE) is audio


def test_equaliser_and_cuts_move_only_their_range() -> None:
    audio = sine(100) + sine(1000) + sine(10000)
    shaped = apply_effects(audio, Effects(eq={1000: -12}, high_cut=5000), RATE)[4410:-4410]
    plain = audio[4410:-4410]
    change = [strength(shaped, hz) - strength(plain, hz) for hz in (100, 1000, 10000)]
    assert abs(change[0]) < 0.5 and abs(change[1] + 12) < 0.5 and change[2] < -30


def test_drive_adds_harmonics_without_folding_back() -> None:
    audio = sine(5000)
    driven = apply_effects(audio, Effects(drive=0.6), RATE)
    assert strength(driven, 15000) > strength(driven, 5000) - 25
    assert strength(driven, RATE - 25000) < strength(driven, 5000) - 60  # the fifth harmonic would fold to 19.1 kHz
    assert abs(level(driven) - level(audio)) < 8


def test_compressor_narrows_the_distance_and_keeps_the_level() -> None:
    audio = torch.cat([sine(300, 1.0, 0.5), sine(300, 1.0, 0.1)])
    even = audio * compressor_gain(audio, 0.8, RATE)
    before = level(audio[20000:40000]) - level(audio[-20000:])
    after = level(even[20000:40000]) - level(even[-20000:])
    assert after < before - 4 and compressor_gain(torch.zeros(2, 5000), 0.5, RATE).eq(1).all()


def test_side_chain_dips_at_every_hit_and_recovers() -> None:
    curve = ducking([1.0, 1.1, 2.0], 12, 0.25)
    gain = follow(curve, 0, 3 * RATE, RATE)
    assert gain[: RATE // 2].eq(1).all() and gain[-RATE // 2 :].eq(1).all()
    for hit in (1.0, 1.1, 2.0):
        assert abs(20 * math.log10(float(gain[round(hit * RATE)])) + 12) < 0.3
    assert (gain[1:] - gain[:-1]).abs().max() < 0.02  # no click


def test_gate_echo_width_and_chorus() -> None:
    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    chopped = apply_effects(sine(400), Effects(volume=[gate("x.", times)]), RATE)
    assert level(chopped[2000:9000]) > -15 and level(chopped[12000:21000]) < -60
    click = torch.zeros(RATE)
    click[1000:1100] = sine(1500, 1)[:100]
    echo = apply_effects(click, Effects(delay=(0.5, 0.5, 0.5)), RATE)
    assert echo.shape[1] > 2 * RATE and level(echo[:, 23050:23400]) > level(echo[:, 45100:45450]) > -90
    assert echo[1, 23050:23400].abs().max() > 2 * echo[0, 23050:23400].abs().max()  # the first echo is on the right
    stereo = torch.stack([sine(300), sine(500)])
    assert torch.allclose(*apply_effects(stereo, Effects(width=0.0), RATE))
    assert not torch.allclose(*apply_effects(sine(300), Effects(chorus=0.5), RATE), atol=0.05)


def test_moving_filter_opens() -> None:
    audio = sine(3000, 2.0)
    swept = apply_effects(audio, Effects(filter=[("low", [(0.0, math.log2(300)), (2.0, math.log2(20000))])]), RATE)
    assert level(swept[2000:20000]) < -40 and abs(level(swept[-20000:-3000]) - level(audio[-20000:-3000])) < 1
    still = apply_effects(audio, Effects(filter=[("low", [(0.0, math.log2(40000))])]), RATE)
    assert (still - audio)[2000:-2000].abs().max() < 0.01


def test_section_tempo_swing_and_ties() -> None:
    score = parse_score(SCORE)
    seconds = [score.time(b) for b in range(13)]
    assert all(b > a for a, b in zip(seconds, seconds[1:]))
    assert 0.5 < seconds[1] < seconds[4] - seconds[3] < 1 and seconds[12] - seconds[4] == pytest.approx(8)
    straight = parse_score(SCORE.replace("swing: {eighths: 1}", ""))
    played, written = (score_notes(s)["lead"] for s in (score, straight))
    assert played[1].start == pytest.approx(score.time(Fraction(2, 3)))  # a full triplet feel
    assert [n.start for n in played[2:]] == [n.start for n in written[2:]]  # triplets and beats stay
    assert score.swung(Fraction(3, 4)) == Fraction(5, 6)


def test_mistakes_in_the_new_settings_are_explained() -> None:
    broken = (SCORE.replace("duck: beat", "duck: lead, gate: abc, eq: {5: 1}, drive: 3").replace("[1, 0]", "[1, 9]")
              .replace("tempo: 60, auto", "tempo: 900, auto").replace("cutoff:", "colour:").replace("eighths", "halves")
              .replace("[0.75, 0.3]", "0.3"))
    with pytest.raises(ScoreError) as error:
        parse_score(broken)
    for expected in ("duck must name", "gate must be", "eq must map", "drive must be", "volume must be a list", "section B: tempo",
                     "cannot move 'colour'", "swing must be", "delay must be"):
        assert expected in str(error.value)


def test_parts_are_shaped_as_written(tmp_path: Path) -> None:
    studio = Studio(ROOT, tmp_path, "cpu")
    score = parse_score(SCORE)
    channels = dict(studio._channels(score))
    lead = channels["lead"].audio
    begin = round(score.time(4) * SAMPLE_RATE)
    gain = level(lead[:, begin + 40000 : begin + 44000]) - level(lead[:, begin + 44200 : begin + 46000])
    assert gain > 8  # the second kick turns it down
    ending = lead[:, begin + round(7.9 * SAMPLE_RATE) :]
    assert level(ending) < -45  # faded, and stays so after the end of the section
    text = SCORE.replace("form:", "loudness: -9\nglue: 0.5\npurpose: commercial\nform:")
    report = studio.render(text)
    assert "Wrote" in report and "part beat is buried in section A" not in report  # it does not play there
    assert "TinySOL" not in studio.credits(score)[0] and studio.credits(score)[1]


def test_layers_of_a_glued_export_still_add_up(tmp_path: Path) -> None:
    text = SCORE.replace("instrument: sawlead", "instrument: sawlead, layer: tune").replace("form:", "glue: 0.6\nloop: [B, B]\nform:")
    Studio(ROOT, tmp_path, "cpu").export(text)
    folder = next(tmp_path.glob("*_game"))
    whole, *parts = (_stereo(folder / f"{name}.wav") for name in ("music", "base", "tune"))
    assert (whole - sum(parts)).abs().max() < 1e-3


def _stereo(path: Path) -> torch.Tensor:
    import wave

    with wave.open(str(path)) as file:
        width, data = file.getsampwidth(), file.readframes(file.getnframes())
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, 2, width).long()
    value = sum(raw[..., i] << (8 * i) for i in range(width))
    full = 1 << (8 * width - 1)
    return (torch.where(value >= full, value - 2 * full, value).double() / full).T


@pytest.mark.parametrize("name", TEXTURES)
def test_noises_fill_their_length_and_grow_denser(name: str) -> None:
    long = synth_tone(name, [(0.0, 60)], 3.0, 110, RATE, seed=2)
    assert long.shape == (2, 3 * RATE) and long.isfinite().all() and float(long.abs().max()) <= 0.5
    assert not torch.equal(long, synth_tone(name, [(0.0, 60)], 3.0, 110, RATE, seed=3))
    quarters = long.square().mean(0).view(4, -1).mean(1)
    assert float(quarters.min()) > 0
    if name == "zap":  # one strike, then dying away
        assert quarters[0] > 5 * quarters[3]
    assert level(texture(name, 60, 3 * RATE, 120, RATE, 2)) > level(texture(name, 60, 3 * RATE, 20, RATE, 2))


def test_noises_do_not_count_as_notes_out_of_key() -> None:
    score = parse_score("""
tempo: 120
beats_per_bar: 4
key: C major
parts: {a: {instrument: glitch}, b: {instrument: violin44}}
sections: {A: {bars: 1, a: "C#4:4", b: "C4:4"}}
form: [A]
""")
    warnings, facts = review(score, {"glitch": (36, 96), "violin44": (55, 100)})
    assert not any("clash" in w for w in warnings) and any("0% of the notes" in f for f in facts)
