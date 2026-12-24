"""Prepare and train every instrument of configs/instruments.yaml. Finished ones are skipped."""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from lnae.datasets.recorded import RecordedConfig, prepare

BASE = "configs/reed_play.yaml"


def build(name: str, entry: dict, steps: int, device: str) -> str:
    steps = entry.get("steps", steps)
    out, low, high = Path("runs") / f"{name}_play", entry["low"], entry["high"]
    if (out / "summary.json").exists():
        return f"{name}: already done"
    data = Path("data/nsynth/prepared") / f"{name}.pt"
    rejected: list[str] = []
    if not data.exists():
        third = (high - low) // 3
        config = RecordedConfig(entry["source"], pitches=(low, high),
                                val_pitches=(low + third // 2, low + 3 * third // 2, low + 5 * third // 2))
        temporary = data.with_suffix(".tmp")
        rejected = prepare(config, temporary, device)
        temporary.replace(data)
    done = subprocess.run(
        [sys.executable, "scripts/train.py", "--config", BASE, "--steps", str(steps), "--out", str(out),
         *(["--resume"] if (out / "last.pt").exists() else []),
         "--set", f"data={data.as_posix()}", f"model.pitch_range=[{low}, {high}]"],
        capture_output=True, text=True)
    if done.returncode:
        return f"{name} FAILED:\n{done.stderr[-1500:]}"
    return f"{name}: {len(rejected)} notes rejected. {done.stdout.strip()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="default: all")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    entries = yaml.safe_load(Path("configs/instruments.yaml").read_text(encoding="utf-8"))
    names = args.names or list(entries)
    with ThreadPoolExecutor(args.parallel) as pool:
        for line in pool.map(lambda n: build(n, entries[n], args.steps, args.device), names):
            print(line, flush=True)


if __name__ == "__main__":
    main()
