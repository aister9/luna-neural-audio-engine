"""Prepare and train the 44.1 kHz instruments and singers of configs/wideband.yaml. Finished ones are skipped."""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml

from lnae.datasets.vsco import prepare_short
from lnae.datasets.wideband import VOWELS, prepare_tinysol, prepare_vocalset
from lnae.training.sharing import PAUSE, step_back


def ready(name: str, entry: dict) -> list[str]:
    """Prepare the notes if needed. Returns the settings of the training."""
    data = Path("data/wideband") / f"{name}.pt"
    rejected: list[str] = []
    if not data.exists():
        if "short" in entry:
            rejected = prepare_short(Path("data/vsco2/audio"), entry["short"], data, "cuda", entry["seconds"])
        elif "tinysol" in entry:
            rejected = prepare_tinysol(Path("data/tinysol"), entry["tinysol"], data, "cuda",
                                       moving=entry.get("moving", False))
        else:
            rejected = prepare_vocalset(Path("data/vocalset"), entry["vocalset"], data, "cuda")
    notes = torch.load(data, weights_only=True, mmap=True)["notes"]
    pitches = [n["pitch"] for n in notes]
    print(f"{name}: {len(notes)} notes, {sum(len(n['audio']) for n in notes) / 44100 / 60:.1f} minutes, "
          f"MIDI {min(pitches):.1f} to {max(pitches):.1f}, {len(rejected)} rejected {rejected[:3]}", flush=True)
    settings = [f"data={data.as_posix()}", f"model.pitch_range=[{int(min(pitches))}, {int(max(pitches)) + 1}]"]
    settings.append(f"all_notes={str(entry.get('all_notes', True)).lower()}")
    if "vocalset" in entry:  # sung notes are short, so segments are too
        settings += [f"model.n_extra={len(VOWELS)}", "segment_seconds=0.45", "batch_size=8", "onset_fraction=0.3"]
    return settings


def build(name: str, entry: dict, steps: int, shared: list[str]) -> str:
    out = Path("runs") / f"{name}_play"
    if (out / "summary.json").exists():
        return f"{name}: already done"
    done = subprocess.run(
        [sys.executable, "scripts/train.py", "--config", "configs/wideband_play.yaml",
         "--steps", str(entry.get("steps", steps)), "--out", str(out), *shared,
         *(["--resume"] if (out / "last.pt").exists() else []), "--set", *ready(name, entry)],
        capture_output=True, text=True)
    return f"{name} FAILED:\n{done.stderr[-1500:]}" if done.returncode else f"{name}: {done.stdout.strip()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="default: all")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--parallel", type=int, default=1, help="2 is faster but leaves little of the computer")
    parser.add_argument("--vram-gb", type=float, default=1.2, help="GPU memory per training (0.5 is used); 0 for no limits")
    parser.add_argument("--gpu-share", type=float, default=0.6, help="share of the time on the GPU")
    parser.add_argument("--pause", action="store_true", help="make running trainings wait, then exit")
    parser.add_argument("--unpause", action="store_true", help="let them go on, then exit")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.pause or args.unpause:
        PAUSE.touch() if args.pause else PAUSE.unlink(missing_ok=True)
        print("paused" if args.pause else "going on")
        return
    shared = ["--vram-gb", str(args.vram_gb), "--gpu-share", str(args.gpu_share)] if args.vram_gb else []
    if args.vram_gb:
        step_back(args.vram_gb)  # the preparation of notes too
    entries = yaml.safe_load(Path("configs/wideband.yaml").read_text(encoding="utf-8"))
    names = args.names or list(entries)
    if args.prepare_only:
        for name in names:
            ready(name, entries[name])
        return
    with ThreadPoolExecutor(args.parallel) as pool:
        for line in pool.map(lambda n: build(n, entries[n], args.steps, shared), names):
            print(line, flush=True)


if __name__ == "__main__":
    main()
