import json
import subprocess
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.composition.chords import parse_chord, voice
from lnae.composition.score import ScoreError, parse_score, review, score_notes
from lnae.composition.server import MODERN, VERSION_KEY, handle
from lnae.composition.studio import Studio
from lnae.dsp import SynthConfig
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.performance.midi import MidiNote
from lnae.performance.performer import Style
from lnae.training.trainer import TrainConfig

ROOT = Path(__file__).parents[1]
SONG = """
title: "Test/../Song 노래"
tempo: 120
beats_per_bar: 4
key: C major
humanize: 0
parts:
  high: {instrument: tiny, length: 0.5}
  low: {instrument: tiny, volume: 0.5}
sections:
  1:
    bars: 2
    high: "C4:1@90 [E4 G4]:2 r:1 | Bb4:1/3 A4:1/3 F#4:1/3 G4:3~"
    low: "C3:4 | C3:4"
  end: {bars: 1, high: "G4:4"}
form: [1, end]
"""


def test_score_timing_ties_and_velocity() -> None:
    score = parse_score(SONG)
    high = [(n.beat, n.beats, n.pitch, n.velocity) for n in score.notes if n.part == "high"]
    third = Fraction(1, 3)
    assert high == [(0, 1, 60, 90), (1, 2, 64, 90), (1, 2, 67, 90), (4, third, 70, 90),
                    (4 + third, third, 69, 90), (4 + 2 * third, third, 66, 90), (5, 7, 67, 90)]
    notes = score_notes(score)
    assert notes["high"][1].start == 0.5 and notes["high"][1].duration == 0.5  # half of 2 beats
    assert score.seconds == 6
    assert score.where(Fraction(9)) == "section end bar 1 (bar 3 of the song)"


def test_every_problem_is_reported_with_its_place() -> None:
    broken = SONG.replace("r:1 |", "r:2 |").replace('"C3:4 | C3:4"', '"C3:4"').replace("[1, end]", "[1, B]")
    with pytest.raises(ScoreError) as error:
        parse_score(broken.replace("tempo: 120", "tempo: fast").replace('"G4:4"', '"H4:4@200"'))
    text = str(error.value)
    for expected in ("tempo must be", "section 1, part high, bar 1: adds up to 5 beats, expected 4",
                     "section 1, part low: has 1 bars, expected 2", "velocity 200", "no section 'B'"):
        assert expected in text


@pytest.mark.parametrize("text", ["", "[1, 2]", "a: [", "title: x", "parts: 3\nsections: 4\nform: 5"])
def test_nonsense_is_a_score_error(text: str) -> None:
    with pytest.raises(ScoreError):
        parse_score(text)


def test_review_finds_clashes_mud_range_and_repetition() -> None:
    score = parse_score("""
tempo: 60
parts: {a: {instrument: x}, b: {instrument: x}}
sections:
  A: {bars: 1, a: "C4:4", b: "Db5:4"}
  B: {bars: 1, a: "C2:4", b: "E2:4"}
form: [A, B, B, B, B]
""")
    text = "\n".join(review(score, {"x": (37, 90)})[0])
    assert "semitone clash held for a beat or more: C4 and C#5 in section A bar 1" in text
    assert "muddy: C2 and E2" in text and "C2 in section B" in text and "same bar 4 times" in text
    clean = parse_score("tempo: 60\nparts: {a: {instrument: x}}\nsections: {A: {bars: 1, a: 'C4:4'}}\nform: [A]")
    assert review(clean, {"x": (37, 90)})[0] == []


RANGES = {"reed": (35, 77), "bass": (22, 63), "keys": (24, 96), "highreed": (52, 86), "flute": (67, 96),
          "eguitar": (40, 84), "guitar": (40, 84), "piano": (33, 96), "pizzicato": (36, 79),
          "lowstrings": (28, 55), "lowbrass": (31, 64), "synthbass": (28, 60),
          "trumpet": (52, 89), "brass": (40, 84), "pad": (36, 84), "pluck": (36, 96)}


@pytest.mark.parametrize("name", ["lantern_waltz", "night_bus", "four_chord_morning", "astral_bloom"])
def test_example_songs_are_valid_and_raise_no_warnings(name: str) -> None:
    score = parse_score((ROOT / "research" / "examples" / f"{name}.yaml").read_text(encoding="utf-8"))
    assert review(score, RANGES)[0] == []


def test_drum_parts_use_drum_names_and_skip_pitch_checks() -> None:
    text = """
tempo: 60
key: C major
parts: {d: {instrument: drums}, a: {instrument: x}}
sections: {A: {bars: 1, d: "[kick hat]:2 snare:2", a: "C4:4"}}
form: [A]
"""
    score = parse_score(text)
    assert sorted(n.pitch for n in score.notes) == [36, 38, 42, 60]
    warnings, facts = review(score, {"x": (50, 70)})
    assert warnings == [] and "part d: 3 hits on kick, snare, hat" in facts
    with pytest.raises(ScoreError, match="'C4' is not a drum"):
        parse_score(text.replace("snare:2", "C4:2"))
    with pytest.raises(ScoreError, match="'kick' is not a pitch"):
        parse_score(text.replace('"C4:4"', '"kick:4"'))


@pytest.fixture(scope="module")
def studio(tmp_path_factory: pytest.TempPathFactory) -> Studio:
    root = tmp_path_factory.mktemp("studio")
    config = ModelConfig(kind="mlp", width=8, hidden_layers=2, order=4, max_release=0.5)
    model = HarmonicNoiseInstrument(config, SynthConfig(n_harmonics=16), 0)
    torch.save({"model": model.state_dict(), "config": asdict(TrainConfig(model=config)),
                "synth": asdict(model.synth)}, root / "tiny.pt")
    (root / "instruments.yaml").write_text("tiny: {checkpoint: tiny.pt, about: A test tone.}")
    return Studio(root, device="cpu")


def test_render_writes_new_versions_inside_the_song_folder(studio: Studio) -> None:
    first, second = studio.render(SONG), studio.render(SONG)
    names = sorted(p.name for p in studio.songs.iterdir())
    assert names == [f"Test_Song_노래-v{v}.{kind}" for v in (1, 2) for kind in ("wav", "yaml")]
    audio, rate = read_wav(studio.songs / names[0], channels=2)
    assert rate == 44100 and audio.shape[1] >= 6 * 44100 and audio.abs().max() > 0
    assert "v1.wav" in first and "v2.wav" in second and "- end:" in first


def test_unknown_instrument_is_explained(studio: Studio) -> None:
    with pytest.raises(ScoreError, match="unknown instruments"):
        studio.check(SONG.replace("tiny", "piano"))


def test_modern_requests_carry_a_result_type_and_reject_other_versions(studio: Studio) -> None:
    from lnae.composition.server import RpcError
    meta = {"_meta": {VERSION_KEY: MODERN}}
    found = handle(studio, "server/discover", meta)
    assert found["supportedVersions"] == [MODERN] and found["resultType"] == "complete"
    with pytest.raises(RpcError) as error:
        handle(studio, "tools/list", {"_meta": {VERSION_KEY: "1900-01-01"}})
    assert error.value.body["code"] == -32022 and error.value.body["data"]["supported"] == [MODERN]
    with pytest.raises(RpcError):  # a legacy client probing without metadata must see an error
        handle(studio, "server/discover", {})


def test_server_process_serves_an_old_client(tmp_path: Path) -> None:
    """The real script, over real pipes, started from another folder."""
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "check_score", "arguments": {"score": "제목: x"}}},
        {"id": 4, "method": "tools/call", "params": {"name": "nothing"}},
        {"id": 5, "method": "ping"},
    ]
    lines = "\n".join(json.dumps({"jsonrpc": "2.0", **m}, ensure_ascii=False) for m in messages) + "\nnot json\n"
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "mcp_server.py")], cwd=tmp_path,
                          input=lines.encode(), capture_output=True, check=True, timeout=120)
    replies = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5, None]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["score_guide", "style_guide", "check_score", "render_song", "export_for_game"]
    assert replies[2]["result"]["isError"] and "unknown key '제목'" in replies[2]["result"]["content"][0]["text"]
    assert replies[3]["error"]["code"] == -32602 and replies[5]["error"]["code"] == -32700


def test_chord_names_and_smooth_voicing() -> None:
    assert parse_chord("Am7") == ((9, 0, 4, 7), None)
    assert parse_chord("Bbmaj7/D") == ((10, 2, 5, 9), 2)
    assert parse_chord("F#m7b5")[0] == (6, 9, 0, 4)
    for wrong in ("H7", "Cfoo", "", "C/"):
        with pytest.raises(ValueError, match="not a known chord"):
            parse_chord(wrong)
    before = None
    for name in ("C", "G", "Am", "F") * 3:
        notes = voice(name, 60, before)
        assert {n % 12 for n in notes} == set(parse_chord(name)[0])
        assert abs(sum(notes) / len(notes) - 60) < 5
        if before:
            assert max(min(abs(n - old) for old in before) for n in notes) <= 3
        before = notes
    assert voice("C/E", 60, None)[0] % 12 == 4


def test_chords_strum_and_part_settings_in_a_score() -> None:
    text = """
tempo: 60
humanize: 0
parts:
  g: {instrument: x, strum: 20, register: C5, legato: true, vibrato: 12}
  h: {instrument: x}
sections: {A: {bars: 1, g: "(Am7):2~ (Am7):2", h: "(F):1 (F):1 C6:1 r:1"}}
form: [A]
"""
    score = parse_score(text)
    held = [n for n in score.notes if n.part == "g"]
    assert len(held) == 4 and all(n.beats == 4 for n in held)  # the tie keeps the voicing
    assert abs(sum(n.pitch for n in held) / 4 - 72) < 5
    assert score.parts["g"].legato and score.parts["g"].vibrato == 12 and score.parts["h"].legato is None
    assert [n.pitch for n in score.notes if n.part == "h"][-1] == 84  # C6 without brackets is a note
    starts = [n.start for n in sorted(score_notes(score)["g"], key=lambda n: n.pitch)]
    assert starts == pytest.approx([0, 0.02, 0.04, 0.06])
    assert max(n.start for n in score_notes(score, strums={"x": 10})["h"][:3]) == pytest.approx(0.02)
    with pytest.raises(ScoreError, match="bar 1: .*not a known chord"):
        parse_score(text.replace("(F):1 (F)", "(Fx):1 (F)"))
    with pytest.raises(ScoreError, match="legato must be"):
        parse_score(text.replace("legato: true", "legato: 3"))


def test_repeated_rests_are_not_reported() -> None:
    text = """
tempo: 60
parts: {a: {instrument: x}}
sections: {A: {bars: 5, a: "BARS"}}
form: [A]
"""
    rests = parse_score(text.replace("BARS", "r:4 | r:4 | r:4 | r:4 | C4:4"))
    notes = parse_score(text.replace("BARS", "C4:4 | C4:4 | C4:4 | C4:4 | r:4"))
    assert not any("in a row" in w for w in review(rests, {"x": (30, 90)})[0])
    assert any("in a row" in w for w in review(notes, {"x": (30, 90)})[0])


def test_sync_puts_beats_on_the_given_seconds() -> None:
    text = """
tempo: 120
humanize: 0
sync: {0: 0, 17/3: 2.0, 8: 5.0}
parts: {a: {instrument: x, length: 1}}
sections: {A: {bars: 3, a: "C4:4 | C4:5/3 D4:7/3 | E4:2 r:2"}}
form: [A]
"""
    notes = score_notes(parse_score(text))["a"]
    assert [n.start for n in notes] == pytest.approx([0, 4 * 6 / 17, 2.0, 5.0])
    assert notes[2].duration == pytest.approx(3.0) and notes[3].duration == pytest.approx(1.0)
    assert parse_score(text).seconds == pytest.approx(7.0)  # after the last point: the tempo
    for wrong, message in (("{0: 0, 8: 0}", "tempo outside"), ("[1, 2]", "must map"), ("{a: 1}", "must map"),
                           ("{4: 0}", "too early")):
        with pytest.raises(ScoreError, match=message):
            parse_score(text.replace("{0: 0, 17/3: 2.0, 8: 5.0}", wrong))


def test_a_list_of_checkpoints_sings_together(studio: Studio) -> None:
    path = studio.entries["tiny"]["checkpoint"]
    studio.entries["choir"] = {**studio.entries["tiny"], "checkpoint": [path, path]}
    note = [MidiNote(0.0, 1.0, 60, 90, 0)]
    one, many = studio._play("tiny", note, 1, 0, Style()), studio._play("choir", note, 5, 0, Style())
    assert len(studio.instrument("choir")) == 2 and one.ndim == 1 and many.shape[0] == 2
    assert 0.3 < float(many.square().sum() / one.square().sum()) < 3  # about as loud as one
    assert studio._range("choir") == studio._range("tiny")
    del studio.entries["choir"]
