"""Repair noise bands that training left far too loud.

The spectral loss hardly sees one loud noise band between the dense partials of low notes. In some instruments one output
has therefore run up to its maximum, 10 to 30 dB above what was measured. The rest of the network is right,
so a gain per pitch and band is enough.
"""

from __future__ import annotations

import torch
from torch import Tensor

from lnae.datasets.synthetic import NoteSegment
from lnae.models.instrument import HarmonicNoiseInstrument

PITCHES = 128
MOST = 3  # bands; more than that is not a runaway output but an instrument learned differently


def noise_repair(model: HarmonicNoiseInstrument, notes: list[dict], allowed: float = 6.0, nearest: int = 7) -> Tensor:
    """Gain [PITCHES, M] in dB, 0 or below, that takes noise down to the measured level.

    `notes` are those of a prepared file. A band is
    repaired if it is `allowed` dB too loud compared with the other bands of the same notes: one that has run away,
    not an instrument whose noise as a whole was learned a little too loud. Sounds that die away are left alone,
    because their noise belongs to the attack.
    """
    rate, device = model.synth.control_rate, next(model.parameters()).device
    before, model.noise_repair = model.noise_repair, None
    pitches, excess, held = [], [], []
    for note in notes:
        end = min(len(note["envelope"]) - 1, round(min(note["duration"], 3.0) * rate))
        if end < 0.2 * rate:
            continue
        steady = slice(end // 3, end)
        extra = torch.tensor([note["extra"]]) if note.get("extra") else None
        segment = NoteSegment(torch.tensor([float(note["pitch"])]), torch.tensor([float(note["velocity"])]),
                              torch.tensor([float(note["duration"])]), torch.tensor([note.get("offset", 0)]),
                              end + 1, note["f0"][None, : end + 1], extra).to(device)
        with torch.no_grad():
            params = model.predict(segment)
        made = (params.noise[0] * params.envelope[0, :, None]).cpu()[steady]
        measured = (note["noise"] * note["envelope"][:, None])[steady]
        level = [10 * x.square().mean(0).clamp_min(1e-14).log10() for x in (made, measured)]
        pitches.append(float(note["pitch"]))
        held.append(float(note["envelope"][end * 3 // 4 : end].mean() / note["envelope"][:end].max()))
        difference = level[0] - level[1]
        excess.append(difference - difference.median())
    model.noise_repair = before
    gain = torch.zeros(PITCHES, model.synth.n_noise_bands)
    if not held or float(torch.tensor(held).median()) < 0.4:
        return gain
    pitch, high = torch.tensor(pitches), torch.stack(excess)
    for p in range(PITCHES):
        near = (pitch - p).abs().argsort()[:nearest]
        typical = high[near].median(0).values
        gain[p] = torch.where(typical > allowed, -typical, 0.0)
    top = model.synth.n_noise_bands - 1  # inaudible, and often wrong without harm
    return gain if int((gain[:, :top] < 0).any(0).sum()) <= MOST else torch.zeros_like(gain)
