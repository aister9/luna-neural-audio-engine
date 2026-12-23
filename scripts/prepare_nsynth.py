"""Analyse one NSynth instrument and write a dataset file for training (research use only)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lnae.datasets.recorded import RecordedConfig, RecordedDataset, prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", default="reed_acoustic_011")
    parser.add_argument("--val-pitches", type=int, nargs="*", default=[41, 53, 65, 71])
    parser.add_argument("--test-pitches", type=int, nargs="*", default=[38, 44, 50, 56, 62, 68, 74])
    parser.add_argument("--test-velocities", type=int, nargs="*", default=[75])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = RecordedConfig(args.instrument, val_pitches=tuple(args.val_pitches),
                            test_pitches=tuple(args.test_pitches),
                            test_velocities=tuple(args.test_velocities))
    out = Path(config.root) / "prepared" / f"{args.instrument}.pt"
    for message in prepare(config, out, args.device):
        print("rejected", message)
    dataset = RecordedDataset(out)
    print(f"wrote {out} ({out.stat().st_size / 2**20:.0f} MiB)")
    for split, notes in sorted(dataset.splits.items()):
        print(f"  {split}: {len(notes)} notes, pitches {sorted({n['pitch'] for n in notes})}, "
              f"velocities {sorted({n['velocity'] for n in notes})}")


if __name__ == "__main__":
    main()
