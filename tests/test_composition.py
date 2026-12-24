import json
import subprocess
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav
from lnae.composition.score import ScoreError, parse_score, review, score_notes
from lnae.composition.server import MODERN, VERSION_KEY, handle
from lnae.composition.studio import Studio
from lnae.dsp import SynthConfig
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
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


RANGES = {"reed": (35, 77), "bass": (22, 63), "keys": (24, 96)}


@pytest.mark.parametrize("name", ["lantern_waltz", "night_bus"])
def test_example_songs_are_valid_and_raise_no_warnings(name: str) -> None:
    score = parse_score((ROOT / "examples" / f"{name}.yaml").read_text(encoding="utf-8"))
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
    assert rate == 16000 and audio.shape[1] >= 6 * 16000 and audio.abs().max() > 0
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
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["score_guide", "check_score", "render_song"]
    assert replies[2]["result"]["isError"] and "unknown key '제목'" in replies[2]["result"]["content"][0]["text"]
    assert replies[3]["error"]["code"] == -32602 and replies[5]["error"]["code"] == -32700
