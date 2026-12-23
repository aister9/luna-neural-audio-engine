"""Does velocity change anything in an NSynth instrument? Compares level, tone and waveforms."""

from __future__ import annotations

import argparse
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VELOCITIES = (25, 50, 75, 100, 127)
RATE = 16000
HARMONICS = np.arange(1, 21)


def analyse(path: Path, pitch: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Harmonic levels in dB relative to their sum, level in dB, and samples of 0.5-2.5 s."""
    with wave.open(str(path)) as reader:
        audio = np.frombuffer(reader.readframes(reader.getnframes()), "<i2") / 32768
    held = audio[RATE // 2 : RATE * 5 // 2]
    power = np.abs(np.fft.rfft(held * np.hanning(len(held)))) ** 2
    frequency = np.fft.rfftfreq(len(held), 1 / RATE)
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    levels = np.full(len(HARMONICS), np.nan)
    for i, k in enumerate(HARMONICS):
        if k * f0 < 7600:
            near = np.abs(frequency - k * f0) < 0.03 * k * f0
            levels[i] = 10 * np.log10(power[near].sum() + 1e-18)
    levels -= 10 * np.log10(np.nansum(10 ** (levels / 10)) + 1e-18)  # 0 above 7.6 kHz
    return np.maximum(levels, -60), 10 * np.log10((held**2).mean() + 1e-14), held


def same_recording(a: np.ndarray, b: np.ndarray) -> bool:
    """True if two notes match after any shift and gain, which byte comparison misses."""
    size = 2 * len(a)
    peak = np.abs(np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size).conj())).max()
    return bool(peak > 0.98 * np.linalg.norm(a) * np.linalg.norm(b))


def survey(root: Path, name: str) -> str:
    notes = {}
    for path in root.glob(f"*/{name}-*.wav"):
        pitch, velocity = (int(x) for x in path.stem.split("-")[1:])
        notes[pitch, velocity] = analyse(path, pitch)
    pitches = sorted(p for p in {p for p, _ in notes} if all((p, v) in notes for v in VELOCITIES))
    if not pitches:
        return f"{name:<22} no pitch has all five velocities"
    steps = list(zip(VELOCITIES, VELOCITIES[1:]))
    tone = [np.median([np.nanmean(np.abs(notes[p, a][0] - notes[p, b][0])) for p in pitches])
            for a, b in steps]
    copies = [np.mean([same_recording(notes[p, a][2], notes[p, b][2]) for p in pitches[::3]])
              for a, b in steps]
    level = [np.median([notes[p, v][1] - notes[p, 25][1] for p in pitches]) for v in VELOCITIES]

    def centroid(levels: np.ndarray) -> float:
        weights = 10 ** (levels / 10)
        return float(np.nansum(weights * HARMONICS) / np.nansum(weights))

    bright = [np.median([centroid(notes[p, v][0]) for p in pitches]) for v in VELOCITIES]
    return (f"{name:<22} pitches {len(pitches)} ({pitches[0]}-{pitches[-1]}) | level dB {np.round(level, 1)}"
            f" | brightness {np.round(bright, 2)} | tone step dB {np.round(tone, 1)}"
            f" | same recording {np.round(copies, 2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nsynth"))
    parser.add_argument("--match", default="acoustic", help="part of the instrument name")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    names = sorted({p.stem.rsplit("-", 2)[0] for p in args.root.glob(f"*/*{args.match}*.wav")})
    print(f"{len(names)} instruments; values are per velocity {VELOCITIES} or per step between them")
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(survey, [args.root] * len(names), names):
            print(line, flush=True)


if __name__ == "__main__":
    main()
