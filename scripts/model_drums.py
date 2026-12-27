"""Measure the percussion of VSCO 2 CE and store it as synthesis parameters. The package holds no recordings."""

from __future__ import annotations

import json
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from lnae.audio.wav import read_pcm
from lnae.datasets.vsco import BANDS, TIMES, analyse_hit

ROOT = Path("data/vsco2/audio/Percussion")
OUT = Path("src/lnae/dsp/drum_models.json")
DRUMS = {  # name: (files, seconds kept, words of the file name from soft to loud; numbers sort themselves)
    "bassdrum": ("BDrumNewhit_v*.wav", 3.0, ()),
    "crash": ("cymbal-crash1_*.wav", 5.0, ("pp", "mp", "mf", "ff")),
    "gong": ("gongHit_*.wav", 8.0, ("p", "mf", "f", "fff")),
    "anvil": ("Anvil_Hit1_v*.wav", 1.5, ()),
    "orchsnare": ("Snare2-HitSN_v*.wav", 0.8, ()),
    **{f"timpani{i}": (f"Timpani/Timpani{i}_Hit_*.wav", 5.0, ()) for i in range(2, 6)},  # of the first only faint strokes exist
}


KEYS = {"timpani2": 46, "timpani3": 49, "timpani4": 52, "timpani5": 54}  # the publisher's SFZ mapping


def layer(name: str, words: tuple[str, ...]) -> int:
    if words:
        return max(i for i, word in enumerate(words) if f"_{word}" in name.replace(".", "_") + "_"
                   and re.search(rf"_{word}(_|\.)", name))
    return int(re.search(r"_v(\d)", name)[1])


def one(job: tuple[str, str, float, tuple[str, ...]]) -> tuple[str, int, dict | None]:
    torch.set_num_threads(1)
    drum, path, seconds, words = job
    audio, rate = read_pcm(path)
    if audio.abs().max() < 0.004:  # mostly the noise of the room
        return drum, 0, None
    onset = int((audio.abs() > 0.05 * audio.abs().max()).nonzero()[0])
    hit = analyse_hit(audio[max(0, onset - 100) :][: round(seconds * rate)], rate)
    return drum, layer(Path(path).name, words), hit


def near(modes: list[list[float]], key: float) -> float:
    """Frequency of the strongest partial within 1.5 semitones of the publisher's key for this kettledrum."""
    note = 440 * 2 ** ((key - 69) / 12)
    return max((m for m in modes if abs(m[0] / note - 1) < 0.09), key=lambda m: m[1] * m[2])[0]


def main() -> None:
    jobs = [(drum, str(path), seconds, words) for drum, (files, seconds, words) in DRUMS.items()
            for path in sorted(ROOT.glob(files))]
    drums: dict[str, dict] = {}
    with ProcessPoolExecutor(3) as pool:
        for drum, number, hit in pool.map(one, jobs):
            if hit is None:
                continue
            entry = drums.setdefault(drum, {"seconds": DRUMS[drum][1], "layers": {}})
            entry["layers"].setdefault(number, []).append(hit)
    for drum, entry in drums.items():
        entry["layers"] = [entry["layers"][n] for n in sorted(entry["layers"])]  # soft to loud
        if drum.startswith("timpani"):
            entry["pitch"] = statistics.median(near(h["modes"], KEYS[drum]) for takes in entry["layers"] for h in takes)
        print(drum, [len(x) for x in entry["layers"]], entry.get("pitch", ""))
    OUT.write_text(json.dumps({
        "source": "Measured from VSCO 2 Community Edition (CC0 1.0), Versilian Studios / Sam Gossner, Simon Dalzell",
        "bands": BANDS.tolist(), "times": TIMES.tolist(), "drums": drums}, separators=(",", ":")), encoding="utf-8")
    print(OUT, OUT.stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main()
