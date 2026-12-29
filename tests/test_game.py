import importlib.util
import json
import math
import re
import struct
import wave
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from lnae.audio.wav import read_wav
from lnae.composition import game
from lnae.composition.balance import buried, section_powers
from lnae.composition.score import ScoreError, parse_score, score_notes
from lnae.composition.studio import Studio
from lnae.datasets.provenance import Provenance
from lnae.dsp import SynthConfig
from lnae.dsp.mixing import lufs
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.training.trainer import TrainConfig

RATE = 44100
SONG = """
title: Battle
tempo: 120
room: 0.5
loop: [A, B]
parts:
  low: {instrument: free, reverb: 0.4}
  high: {instrument: free, layer: fight, reverb: 0.4}
  hits: {instrument: drums, layer: fight}
sections:
  intro: {bars: 1, low: "C3:4@70"}
  A: {bars: 1, low: "C3:2 E3:2", high: "C4:1 E4:1 G4:2", hits: "kick:1 snare:1 kick:1 snare:1"}
  B: {bars: 1, low: "G3:4@100", high: "G4:4@100"}
  end: {bars: 1, low: "C3:4"}
form: [intro, A, B, end]
"""


@pytest.fixture(scope="module")
def studio(tmp_path_factory: pytest.TempPathFactory) -> Studio:
    root = tmp_path_factory.mktemp("game")
    model = HarmonicNoiseInstrument(ModelConfig(kind="mlp", width=8, hidden_layers=1), SynthConfig(), 0)
    listing = ""
    for name, free in (("free", True), ("shut", False)):
        origin = Provenance(f"set/{name}", f"Source {name}", "CC BY 4.0", free)
        torch.save({"model": model.state_dict(), "config": asdict(TrainConfig(model=model.config)),
                    "synth": asdict(model.synth), "provenance": asdict(origin)}, root / f"{name}.pt")
        listing += f"{name}: {{checkpoint: {name}.pt, about: A test tone.}}\n"
    (root / "instruments.yaml").write_text(listing)
    (root / "research").mkdir()
    (root / "research" / "instruments.yaml").write_text("lab: {checkpoint: shut.pt, about: A test tone.}")
    return Studio(root, device="cpu")


def test_lufs_matches_the_reference_tone() -> None:
    time = torch.arange(5 * 48000) / 48000
    tone = 10 ** (-23 / 20) * torch.sin(2 * math.pi * 1000 * time)
    assert lufs(torch.stack([tone, tone]), 48000) == pytest.approx(-23.0, abs=0.1)  # EBU Tech 3341, case 1
    assert lufs(torch.zeros(2, 1000), 48000) == -120.0


def test_a_joined_loop_repeats_exactly_and_keeps_the_ringing_end() -> None:
    lead, begin, length = 5, 40, 100
    body = torch.zeros(2, lead + length + 30)
    body[:, lead] = 1.0
    body[:, lead + length - 1 :] = 0.5  # rings 30 samples into the next pass
    result = game.join({"a": torch.ones(2, 50)}, {"a": body}, begin, length, lead)
    audio = result.layers["a"]
    assert result.end - result.start == length and result.start >= begin + 30
    assert audio[0, begin + length] == 1.5  # the end of the first pass under the start of the second
    assert torch.equal(audio[:, result.start : result.start + lead], audio[:, result.end : result.end + lead])


def test_a_tail_longer_than_the_loop_still_settles() -> None:
    body = torch.ones(2, 250)
    result = game.join({}, {"a": body}, 0, 100, 0)
    assert result.start == 150 and torch.all(result.layers["a"][0, result.start : result.end] <= 3)
    assert result.layers["a"][0, 160] == 2 and result.layers["a"][0, 210] == 3


def test_export_loops_seamlessly_and_layers_add_up(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(game, "find_ffmpeg", lambda: None)
    report = studio.export(SONG)
    folder = next(studio.songs.glob("Battle*_game"))
    cues = json.loads((folder / "cues.json").read_text(encoding="utf-8"))
    start, end = cues["loop"]["start"], cues["loop"]["end"]
    assert end - start == 4 * RATE and cues["layers"] == ["base", "fight"] and cues["commercial_use"]
    assert [b["section"] for b in cues["bars"]] == ["intro", "A", "B", "A"]
    music, _ = read_wav(folder / "music.wav", 2)
    assert music.shape[1] == end and cues["loudness_lufs"] == pytest.approx(-16, abs=1)
    step = (music[:, start] - music[:, end - 1]).abs().max()
    assert step <= (music[:, 1:] - music[:, :-1]).abs().max()  # the jump is no larger than any other step
    # what follows the start also follows the end: the last 10 ms equal those before the start
    assert torch.allclose(music[:, end - 441 :], music[:, start - 441 : start], atol=3e-3)
    layers = sum(read_wav(folder / f"{name}.wav", 2)[0] for name in cues["layers"])
    assert torch.allclose(layers, music, atol=1e-4)
    split = [read_wav(folder / "split" / f"music_{part}.wav", 2)[0] for part in ("intro", "loop")]
    assert torch.equal(torch.cat(split, 1), music)
    assert (folder / "ending.wav").exists() and "Source free" in (folder / "CREDITS.txt").read_text()
    assert "Loop from" in report


def test_wav_carries_its_loop_points_and_stays_readable(studio: Studio) -> None:
    path = next(studio.songs.glob("Battle*_game")) / "music.wav"
    data = path.read_bytes()
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    at = data.rindex(b"smpl")
    fields = struct.unpack("<15I", data[at + 8 : at + 68])
    with wave.open(str(path)) as handle:
        assert fields[7] == 1 and fields[12] + 1 == handle.getnframes()


def test_a_stinger_without_a_loop_rings_out(studio: Studio, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(game, "find_ffmpeg", lambda: None)
    studio.export(SONG.replace("loop: [A, B]", "").replace("Battle", "Victory").replace("[intro, A, B, end]", "[A]"))
    folder = next(studio.songs.glob("Victory*_game"))
    assert json.loads((folder / "cues.json").read_text())["loop"] is None
    assert read_wav(folder / "music.wav", 2)[0].shape[1] > 2 * RATE and not (folder / "split").exists()


def test_commercial_scores_refuse_uncleared_instruments(studio: Studio) -> None:
    studio.check(SONG + "purpose: commercial\n")
    with pytest.raises(ScoreError, match="shut.*Cleared instruments: free, drums"):
        studio.check(SONG.replace("instrument: free, layer", "instrument: shut, layer") + "purpose: commercial\n")
    assert not studio.credits(parse_score(SONG.replace("instrument: free, layer", "instrument: shut, layer")))[1]


def test_research_instruments_must_be_asked_for(studio: Studio) -> None:
    song = SONG.replace("instrument: free, layer", "instrument: lab, layer")
    for text in (song, song + "purpose: commercial\n"):
        with pytest.raises(ScoreError, match="'lab'.*research only.*purpose: research"):
            studio.check(text)
    studio.check(song + "purpose: research\n")
    assert "lab" not in studio.guide()


def test_missing_weights_are_explained(studio: Studio, tmp_path: Path) -> None:
    (tmp_path / "instruments.yaml").write_text((studio.root / "instruments.yaml").read_text())
    with pytest.raises(ScoreError, match="no weights for .'free'.*README"):
        Studio(tmp_path, device="cpu").check(SONG)


def test_studio_works_without_the_research_folder(studio: Studio, tmp_path: Path) -> None:
    for name in ("instruments.yaml", "free.pt", "shut.pt"):
        (tmp_path / name).write_bytes((studio.root / name).read_bytes())
    alone = Studio(tmp_path, device="cpu")
    alone.check(SONG)
    with pytest.raises(ScoreError, match="unknown instruments"):
        alone.check(SONG.replace("instrument: free, layer", "instrument: lab, layer") + "purpose: research\n")


@pytest.mark.parametrize("loop", ["[B, A]", "[A]", "[A, X]", "A"])
def test_impossible_loops_are_explained(loop: str) -> None:
    with pytest.raises(ScoreError, match="loop"):
        parse_score(SONG.replace("[A, B]\n", loop + "\n", 1))


def test_a_span_plays_the_same_notes_as_the_whole_song() -> None:
    score = parse_score(SONG)
    whole, part = score_notes(score)["low"], score_notes(score, span=score.loop)["low"]
    assert part == whole[1:4]


def test_tremolo_splits_long_notes_only() -> None:
    score = parse_score(SONG.replace("layer: fight, reverb", "layer: fight, tremolo: 12, reverb"))
    notes = [n for n in score_notes(score)["high"] if n.start < 3.9]
    assert [sum(n.pitch == p for n in notes) for p in (60, 64)] == [6, 6]
    assert len({n.velocity for n in notes}) > 3


def test_themes_are_written_out_and_moved() -> None:
    song = SONG.replace('low: "C3:2 E3:2"', 'low: "{motto-12}"').replace('high: "C4:1 E4:1 G4:2"', 'high: "{motto}"')
    score = parse_score(song + 'themes: {motto: "C4:1@90 Eb4:1 G4:2"}\n')
    assert [n.pitch for n in score.notes if n.part == "high"][:3] == [60, 63, 67]
    assert [n.pitch for n in score.notes if n.part == "low"][1:4] == [48, 51, 55]
    with pytest.raises(ScoreError, match="no theme 'motto'"):
        parse_score(song)


def test_only_the_covered_part_is_reported_as_buried() -> None:
    time = torch.arange(RATE) / RATE
    tone = lambda f, a: a * torch.sin(2 * math.pi * f * time)  # noqa: E731
    parts = {"loud": tone(300, 1.0), "covered": tone(330, 0.05), "soft but alone": tone(3000, 0.05)}
    lines = buried({n: section_powers(a, [("A", 0, RATE)], RATE) for n, a in parts.items()}, dict.fromkeys(parts, 0.5))
    assert len(lines) == 1 and "part covered is buried in section A (-26 dB" in lines[0] and "volume 2.00" in lines[0]


def test_every_instrument_in_the_style_guide_exists() -> None:
    root = Path(__file__).parents[1]
    listed = yaml.safe_load((root / "instruments.yaml").read_text(encoding="utf-8"))
    named = set(re.findall(r"\b(?:\w+44|(?:wo)?men_\w+)\b", Studio.styles()))
    assert named and named <= set(listed)


def test_a_version_wins_only_in_both_orders() -> None:
    spec = importlib.util.spec_from_file_location("listen_review", Path(__file__).parents[1] / "scripts/listen_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.scores('text\n{"A": 5.9, "B": 6.9}') == (5.9, 6.9)
    assert "new version is better" in module.verdict((5.9, 6.9), (7.0, 6.0))
    assert "Undecided" in module.verdict((5.9, 6.9), (5.9, 6.9))


@pytest.mark.parametrize("folder", ["", "research"])
def test_listed_weights_exist_and_are_in_the_right_list(folder: str) -> None:
    root = Path(__file__).parents[1]
    listed = yaml.safe_load((root / folder / "instruments.yaml").read_text(encoding="utf-8"))
    used = set()
    for name, entry in listed.items():
        paths = entry.get("checkpoint", [])
        assert paths or "voice" in entry or "synth" in entry, name
        for path in [paths] if isinstance(paths, str) else paths:
            if folder and not (root / path).is_file():
                continue  # not distributed
            state = torch.load(root / path, map_location="cpu", weights_only=True)
            assert state["provenance"]["source"] and "optimizer" not in state
            assert state["provenance"]["commercial_use"] == (folder == ""), name
            used.add(root / path)
        assert ("research use only" in entry["about"]) == (folder == "research"), name
    assert used == set((root / folder / "weights").glob("*.pt"))


def test_every_example_can_be_played() -> None:
    root = Path(__file__).parents[1]
    studio = Studio(root, device="cpu")
    trained = any((root / "research" / "weights").glob("*.pt"))
    for path in [*(root / "examples").glob("*.yaml"), *(((root / "research" / "examples").glob("*.yaml")) if trained else ())]:
        studio.check(path.read_text(encoding="utf-8"))
