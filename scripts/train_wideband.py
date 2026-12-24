"""Prepare and train 44.1 kHz instruments from TinySOL or singers from VocalSet. Finished ones are skipped."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

from lnae.datasets.wideband import VOWELS, prepare_tinysol, prepare_vocalset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["tinysol", "vocalset"])
    parser.add_argument("name", help="'Trumpet in C' as in the metadata, or a singer such as female8")
    parser.add_argument("--out", required=True, help="name of the run and of the prepared file")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    data = Path("data/wideband") / f"{args.out}.pt"
    if not data.exists():
        prepare = prepare_tinysol if args.source == "tinysol" else prepare_vocalset
        for message in prepare(Path("data") / args.source, args.name, data, "cuda"):
            print("rejected", message)
    notes = torch.load(data, weights_only=True)["notes"]
    pitches = [n["pitch"] for n in notes]
    print(f"{args.out}: {len(notes)} notes, {sum(len(n['audio']) for n in notes) / 44100 / 60:.1f} minutes, "
          f"MIDI {min(pitches):.1f} to {max(pitches):.1f}")
    out = Path("runs") / f"{args.out}_play"
    if args.prepare_only or (out / "summary.json").exists():
        return
    settings = [f"data={data.as_posix()}", f"model.pitch_range=[{int(min(pitches))}, {int(max(pitches)) + 1}]"]
    if args.source == "vocalset":  # sung notes are short, so segments are too
        settings += [f"model.n_extra={len(VOWELS)}", "segment_seconds=0.45", "batch_size=8", "onset_fraction=0.3"]
    subprocess.run([sys.executable, "scripts/train.py", "--config", "configs/wideband_play.yaml",
                    "--steps", str(args.steps), "--out", str(out),
                    *(["--resume"] if (out / "last.pt").exists() else []), "--set", *settings], check=True)


if __name__ == "__main__":
    main()
