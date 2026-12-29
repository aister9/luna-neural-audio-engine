"""Partials that move as measured in recordings."""

import math
from pathlib import Path

import torch

from lnae.performance.midi import MidiNote
from lnae.performance.performer import Performer, Style
from lnae.training.motion import _bands, measure_motion, wander
from lnae.training.trainer import load_instrument

ROOT = Path(__file__).parents[1]
RATE = 252


def test_wander_has_the_measured_size_and_share() -> None:
    motion = {"own": torch.tensor([[1.0] * 30, [0.8] * 30, [0.5] * 30, [0.2] * 30]), "common": torch.tensor([0.2] * 4)}
    curves = wander(motion, 40 * RATE, 30, RATE, torch.Generator().manual_seed(1))
    assert curves.shape == (40 * RATE, 30)
    assert abs(float(curves.std(0).mean()) - math.sqrt(1 + 0.64 + 0.25 + 0.04)) < 0.1
    assert 0.12 < float(curves.mean(1).var() / curves.var(0).mean()) < 0.35
    again = wander(motion, 40 * RATE, 30, RATE, torch.Generator().manual_seed(1))
    assert torch.equal(curves, again)


def test_measuring_finds_what_was_put_in() -> None:
    model, _ = load_instrument(ROOT / "weights" / "violin44.pt")
    frames, count = 4 * RATE + 1, model.synth.n_harmonics
    put = {"own": torch.tensor([[0.0], [0.0], [1.5], [0.0]]).expand(4, count), "common": torch.zeros(4)}
    notes = []
    for i in range(8):
        wave = wander(put, frames, count, RATE, torch.Generator().manual_seed(i))
        notes.append({"pitch": 60 + i, "velocity": 80, "duration": 3.5, "f0": torch.full((frames,), 262.0 * 2 ** (i / 12)),
                      "envelope": torch.ones(frames), "harmonics": 0.1 * 10 ** (wave / 20),
                      "reliable": torch.ones(frames, count, dtype=torch.bool)})
    found = measure_motion(model, notes)
    assert abs(float(found["own"][2].mean()) - 1.5) < 0.15 and float(found["own"][1].max()) < 0.2 and float(found["body"]) == 0
    assert measure_motion(model, [{**n, "duration": 0.3} for n in notes]) is None


def test_violin_partials_move_apart_but_the_level_stays() -> None:
    model, _ = load_instrument(ROOT / "weights" / "violin44.pt")
    note = [MidiNote(0.0, 4.0, 69, 90, 0)]

    def course(style: Style) -> torch.Tensor:
        return Performer(model).parameters(note, style, 3).harmonics[0, RATE : 3 * RATE, :12]

    still, moving = course(Style(vibrato=9)), course(Style(vibrato=9, motion=1.0))
    apart = 20 * (moving / still).log10()
    assert float(apart.std(0).mean()) > 0.8
    whole = 10 * (moving.square().sum(1) / still.square().sum(1)).log10()
    fast = _bands(torch.cat([whole[:, None], apart], 1), RATE)[2]  # 9 to 30 Hz
    assert float(fast[:, 0].std()) < 0.8 * float(fast[:, 1:].std(0).mean())


def test_the_steady_fundamental_keeps_its_own_size() -> None:
    motion = load_instrument(ROOT / "weights" / "flute44.pt")[0].motion
    assert float(motion["own"][1, 0]) < 0.6 * float(motion["own"][1, 1:8].mean())
