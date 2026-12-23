"""Render the synthetic instrument dataset."""

from __future__ import annotations

import argparse
import collections
import json

import torch

from lnae.config import load_config
from lnae.datasets.synthetic import DatasetConfig, generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/synthetic_dataset.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    path = generate_dataset(load_config(args.config, DatasetConfig), args.device)
    notes = json.loads(path.read_text(encoding="utf-8"))["notes"]
    size = sum(f.stat().st_size for f in path.parent.rglob("*.wav")) / 1e6
    print(f"{len(notes)} notes, {size:.1f} MB, peak {max(n['peak'] for n in notes):.3f}")
    print(dict(collections.Counter(n["split"] for n in notes)))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
