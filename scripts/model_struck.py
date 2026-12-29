"""Measure the struck and plucked instruments of configs/struck.yaml and store them as partials and noise in weights/."""

from __future__ import annotations

import argparse
import math
import re
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from torch import Tensor

from lnae.audio.wav import read_pcm
from lnae.datasets.modes import FINE, EDGES, TIMES, band_powers, find_partials, strongest
from lnae.datasets.provenance import Provenance
from lnae.datasets.vsco import SOURCE, STEPS
from lnae.dsp.struck import band_of, middles, steps


def pitch_of(name: str, entry: dict) -> int:
    if "first" in entry:  # numbered files
        return min(entry["first"] + entry["step"] * int(re.search(r"_(\d+)\.wav$", name)[1]), entry.get("last", 127))
    step, octave = re.search(r"(?:^|_)([A-G][#s]?)(-?\d)(?=[_.])", name).groups()
    return 12 * (int(octave) + entry["octave"]) + STEPS[step[0]] + (len(step) == 2)


def even_out(notes: list[dict], slope: float = 1.5) -> None:
    """For recordings whose levels do not tell how hard was played: every note gets the level of its neighbours, and a strength
    is as much softer than the hardest as (velocity)^slope says."""
    total = [10 * math.log10(float((10 ** (n["level"] / 10)).sum())) for n in notes]
    top = max(n["velocity"] for n in notes)
    middle = {v: statistics.median(t for t, n in zip(total, notes) if n["velocity"] == v) for v in {n["velocity"] for n in notes}}
    for note, own in zip(notes, total):
        near = statistics.median(t - middle[n["velocity"]] for t, n in zip(total, notes) if abs(n["pitch"] - note["pitch"]) <= 5)
        change = middle[top] + 20 * slope * math.log10(note["velocity"] / top) + near - own
        note["partials"][:, 2:] *= 10 ** (change / 20)
        note["noise"] *= 10 ** (change / 20)
        note["level"] += change
        note["peak"] *= 10 ** (change / 20)


def detune(table: Tensor, expected: float, bars: bool) -> float:
    """Cents above the expected pitch: the middle of the lowest partials, or the fundamental alone for bars."""
    found = []
    for k in (1,) if bars else (1, 2, 3, 4):
        near = table[(table[:, 0] / (k * expected)).log2().abs() < 0.05]
        if len(near):
            strength = near[:, 2:].square().sum(1) / near[:, 1]
            found.append(1200 * math.log2(float(near[strength.argmax(), 0]) / (k * expected)))
    return sorted(found)[len(found) // 2] if found else float("nan")


def measure(path: Path, pitch: int, partials: int, bars: bool, device: str, times: tuple[float, ...] = TIMES,
            skip: float = 0.015) -> dict:
    audio, rate = read_pcm(path, stereo=True)
    audio = audio.to(device)
    loud = audio.abs().amax(0)
    start = max(0, int((loud > 0.05 * loud.max()).nonzero()[0]) - rate // 1000)
    audio = audio[:, start:]
    level = 10 * audio.square().sum(0).view(-1)[: audio.shape[1] // 1024 * 1024].view(-1, 1024).mean(1).clamp_min(1e-12).log10()
    seconds = min(audio.shape[1] / rate, (int((level > level.max() - 62).nonzero()[-1]) + 1) * 1024 / rate)
    s, a = strongest(*find_partials(audio, rate, skip), partials)
    span = min(audio.shape[1], 4 * rate)
    time = torch.arange(span, device=device).double() / rate
    real = audio[:, :span]
    whole = band_powers(real, rate, times)
    # Followed back to the stroke, fast partials are far too loud; hold each band to what was recorded.
    ringing = torch.zeros(2, span, dtype=torch.float64, device=device)
    onset = torch.ones(len(EDGES) - 1, len(times), dtype=torch.float64, device=device)
    edges = torch.tensor(EDGES, device=device).double()
    axis, at = middles(edges.new_tensor(times)), (time + 0.002).log()
    band = band_of(s.imag / (2 * math.pi), edges)
    for i in band.unique().tolist():
        mine = band == i
        part = torch.zeros_like(ringing)
        for some_s, some_a in zip(s[mine].split(32), a[:, mine].split(32, 1)):
            part += (some_a[:, None] * torch.exp(time[:, None] * some_s)).sum(2).real
        made = band_powers(part, rate, times).sum(0).sum(0)
        onset[i] = (whole[:, i].sum(0) / made.clamp_min(1e-20)).clamp_max(1).sqrt()
        ringing += part * steps(at, axis, onset[i])
    rest = band_powers(real - ringing, rate, times)
    # What is missing, but never more than the recording has and only as much as the partials leave over.
    made = band_powers(ringing, rate, times)
    noise = torch.minimum(rest, (whole - made).clamp_min(0.02 * rest)).clamp_min(0).sqrt()
    half = band_powers(real[:, : rate // 2], rate, times)
    borders = torch.tensor([min(t, 0.5) for t in (*times, 2 * times[-1])], device=device).double()
    level = 10 * ((half.sum(0) * borders.diff()).sum(1) + 1e-12).log10()
    begin, end = round(0.05 * rate), min(span, rate)
    error = 10 * math.log10(float((real - ringing)[:, begin:end].square().sum() / real[:, begin:end].square().sum()))
    table = torch.stack([s.imag / (2 * math.pi), -s.real, a[0].real, a[0].imag, a[1].real, a[1].imag], 1)
    cents = detune(table, 440 * 2 ** ((pitch - 69) / 12), bars)
    return {"partials": table.float().cpu(), "noise": noise.float().cpu(), "onset": onset.float().cpu(), "level": level.float().cpu(),
            "seconds": seconds, "error": error, "cents": cents, "peak": float(audio.abs().max())}


def build(name: str, entry: dict, device: str) -> None:
    if "sections" in entry:  # several groups of players share the range; each was recorded at its own level
        notes = []
        for section in entry["sections"]:
            group = collect({**entry, **section}, device)
            even_out(group, 2.0)  # as the held strings are played
            loud = statistics.median(10 * math.log10(float((10 ** (n["level"] / 10)).sum())) for n in group if n["velocity"] == max(n["velocity"] for n in group))
            for note in group:
                note["partials"][:, 2:] *= 10 ** (-loud / 20)
                note["noise"] *= 10 ** (-loud / 20)
                note["level"] -= loud
                note["peak"] *= 10 ** (-loud / 20)
            notes += group
    else:
        notes = collect(entry, device)
        if entry.get("even"):
            even_out(notes)
    notes.sort(key=lambda n: (n["pitch"], n["velocity"]))
    save(name, entry, notes)


def collect(entry: dict, device: str) -> list[dict]:
    notes = []
    low, high = entry.get("pitches", (0, 127))
    for velocity, pattern in entry["files"].items():
        for path in sorted(Path(entry["folder"]).glob(pattern)):
            if path.name in entry.get("skip", ()):
                continue
            pitch = pitch_of(path.name, entry)
            if not low <= pitch <= high:
                continue
            strings = entry.get("strings", {"": [0, 127]})  # of the places where a pitch can be played, only one
            if not any(string in path.name and lowest <= pitch <= highest for string, (lowest, highest) in strings.items()):
                continue
            notes.append({"pitch": pitch, "velocity": velocity, "file": path.name,
                          **measure(path, pitch, entry.get("partials", 140), entry.get("bars", False), device, FINE if entry.get("fine") else TIMES)})
    return notes


def save(name: str, entry: dict, notes: list[dict]) -> None:
    folder = entry["folder"]
    gain = 0.5 / max(n["peak"] for n in notes)
    first = torch.tensor([0, *(len(n["partials"]) for n in notes)]).cumsum(0)
    partials = torch.cat([n["partials"] for n in notes])
    partials[:, 2:] *= gain
    pitches = [n["pitch"] for n in notes]
    out = Path("weights") / f"{name}.pt"
    torch.save({
        "pitch": torch.tensor(pitches).float(), "velocity": torch.tensor([n["velocity"] for n in notes]).float(),
        "cents": torch.tensor([n["cents"] if abs(n["cents"]) < 60 else 0.0 for n in notes]),
        "seconds": torch.tensor([n["seconds"] for n in notes]), "first": first, "partials": partials,
        "noise": torch.stack([n["noise"] for n in notes]) * gain,
        "onset": torch.stack([n["onset"] for n in notes]),
        "level": torch.stack([n["level"] for n in notes]) + 20 * math.log10(gain),
        "edges": torch.tensor(EDGES), "times": torch.tensor(FINE if entry.get("fine") else TIMES), "near": float(entry.get("near", 0)),
        "low": float(min(pitches) - 2), "high": float(entry.get("high", max(pitches) + 2)),
        "provenance": asdict(Provenance(folder.split("data/")[1].replace("/audio", ""), entry.get("source", SOURCE), "CC0 1.0", True))}, out)
    errors = torch.tensor([n["error"] for n in notes])
    print(f"{name}: {len(notes)} notes, {len(partials)} partials, {out.stat().st_size / 1000:.0f} kB; what the partials miss from 0.05 to 1 s: "
          f"median {errors.median():.1f} dB, worst {errors.max():.1f} dB", flush=True)
    for note in notes:
        if not abs(note["cents"]) < 30 or note["error"] > -8:
            print(f"  {note['file']}: MIDI {note['pitch']}, {note['cents']:+.0f} cents, {note['error']:.1f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="default: all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    entries = yaml.safe_load(Path("configs/struck.yaml").read_text(encoding="utf-8"))
    for name in args.names or list(entries):
        build(name, entries[name], args.device)


if __name__ == "__main__":
    main()
