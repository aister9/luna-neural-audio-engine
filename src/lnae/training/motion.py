"""How the partials of recorded notes move, which training averages away.

A network that knows only pitch, strength and time gives every partial a smooth course. In recordings each partial also
wanders on its own, and vibrato moves each differently, because it slides along the resonances of the body. Without that all partials
move as one, which sounds like a synthesiser. A few standard deviations per partial describe it; no recording is kept.
"""

from __future__ import annotations

import torch
from torch import Tensor

from lnae.datasets.synthetic import NoteSegment
from lnae.models.instrument import HarmonicNoiseInstrument

BANDS = ((0.3, 4.0), (4.0, 9.0), (9.0, 30.0), (30.0, 100.0))  # Hz; vibrato lies in the second
SKIP, SPAN = 0.5, 2.0  # seconds after the onset at which measuring starts, and how long it lasts
FEWEST = 5  # notes in which a partial must stand clear of the noise


def _bands(x: Tensor, rate: int) -> list[Tensor]:
    spectrum = torch.fft.rfft(x - x.mean(0), dim=0)
    hertz = torch.fft.rfftfreq(len(x), 1 / rate)
    return [torch.fft.irfft(spectrum * ((hertz >= low) & (hertz < high))[:, None], len(x), dim=0) for low, high in BANDS]


def _decibels(x: Tensor) -> Tensor:
    return 20 * x.clamp_min(1e-7).log10()


def measure_motion(model: HarmonicNoiseInstrument, notes: list[dict]) -> dict[str, Tensor] | None:
    """What has to be added to the network, or None for sounds that are not held.

    `own` [bands, K]: standard deviation in dB of each partial, without what the network has and what vibrato causes.
    `common` [bands]: share of that variance in which all partials move together.
    `body` []: dB by which vibrato moves a partial per cent, 0 if the recordings have no vibrato.
    """
    rate, device = model.synth.control_rate, next(model.parameters()).device
    part = slice(round(SKIP * rate), round((SKIP + SPAN) * rate))
    recorded, learned, clear, common, explained, slopes = [], [], [], [], [], []
    for note in notes:
        if note["duration"] < SKIP + SPAN + 0.1 or note.get("offset") or len(note["envelope"]) < part.stop:
            continue
        sure = note["reliable"][part].float().mean(0) > 0.97
        if int(sure.sum()) < 3:
            continue
        frames = part.stop
        extra = torch.tensor([note["extra"]]) if note.get("extra") else None
        segment = NoteSegment(torch.tensor([float(note["pitch"])]), torch.tensor([float(note["velocity"])]),
                              torch.tensor([float(note["duration"])]), torch.tensor([0]), frames,
                              note["f0"][None, :frames], extra).to(device)
        with torch.no_grad():
            params = model.predict(segment)
        made = _bands(_decibels((params.harmonics[0] * params.envelope[0, :, None])[part].cpu()), rate)
        real = _bands(_decibels((note["harmonics"] * note["envelope"][:, None])[part]), rate)
        first = sure.nonzero()[:20, 0]
        recorded.append(torch.stack([x.var(0) for x in real]))
        learned.append(torch.stack([x.var(0) for x in made]))
        clear.append(sure)
        common.append(torch.stack([x[:, first].mean(1).var() / x[:, first].var(0).mean() for x in real]))
        cents = 1200 * (note["f0"][part] / note["f0"][part].median()).log2()
        shake = _bands(cents[:, None], rate)[1][:, 0]
        if float(shake.std()) > 2:
            course = torch.stack([shake, torch.gradient(shake)[0] * 8], 1)  # and what comes a little early or late
            moved = real[1][:, first]
            slope = torch.linalg.lstsq(course, moved).solution
            explained.append(float(1 - (moved - course @ slope).var(0).mean() / moved.var(0).mean()))
            slopes.append(float(slope.norm(dim=0).median()))
    if len(clear) < FEWEST:
        return None
    clear_, real_, made_ = torch.stack(clear), torch.stack(recorded), torch.stack(learned)
    count = clear_.shape[1]
    own = torch.zeros(len(BANDS), count)
    known = [k for k in range(count) if int(clear_[:, k].sum()) >= FEWEST]
    if not known:
        return None
    vibrato = len(slopes) > len(clear) / 2
    for band in range(len(BANDS)):
        for k in known:
            rows = clear_[:, k]
            missing = real_[rows, band, k].median() - made_[rows, band, k].median()  # a few takes are far less steady than the rest
            if vibrato and band == 1:
                missing = missing * (1 - torch.tensor(explained).median())
            own[band, k] = missing.clamp_min(0).sqrt()
    places = torch.tensor(known)
    nearest = (torch.arange(count)[:, None] - places).abs().argmin(1)
    own = own[:, places[nearest]]
    wide = torch.nn.functional.pad(own[:, None], (1, 1), mode="replicate")
    # The strongest partials carry the level and are steadier than their neighbours, so only the higher ones are smoothed.
    own[:, 8:] = torch.nn.functional.avg_pool1d(wide, 3, 1)[:, 0, 8:]
    return {"own": own, "common": torch.stack(common).median(0).values,
            "body": torch.tensor(slopes).median() if vibrato else torch.tensor(0.0)}


def wander(motion: dict[str, Tensor], frames: int, count: int, rate: int, generator: torch.Generator) -> Tensor:
    """Random curves [F, count] in dB that move as measured."""
    size = max(rate, frames + rate // 4)
    size += size % 2
    hertz = torch.fft.rfftfreq(size, 1 / rate)
    draw = torch.randn(2, len(hertz), count + 1, generator=generator)
    noise = torch.complex(draw[0], draw[1]) / 2**0.5
    spectrum = torch.zeros(len(hertz), count, dtype=torch.complex64)
    for band, (low, high) in enumerate(BANDS):
        inside = (hertz >= low) & (hertz < high)
        share, bins = motion["common"][band].clamp(0, 1), int(inside.sum())
        mixed = (1 - share).sqrt() * noise[inside, 1:] + share.sqrt() * noise[inside, :1]
        spectrum[inside] = mixed * motion["own"][band, :count] * (size / (2 * bins) ** 0.5)
    return torch.fft.irfft(spectrum, size, dim=0)[:frames]
