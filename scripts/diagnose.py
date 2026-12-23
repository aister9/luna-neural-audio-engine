"""Where do the final E4 (or E3) models go wrong? By velocity seen or unseen, and by noise level."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lnae.datasets.synthetic import Batch, NoteDataset
from lnae.models import MODEL_KINDS
from lnae.models.instrument import HarmonicNoiseInstrument
from lnae.training.metrics import evaluate
from lnae.training.trainer import load_instrument

LEVELS = (-80, -70, -60, -50, -40, 0)  # dB, edges of the noise-band groups


@torch.no_grad()
def noise_bias(model: HarmonicNoiseInstrument, batches: list[Batch]) -> tuple[list[float], float]:
    """Mean dB error of the noise bands grouped by true level, and of total noise power."""
    count, error, power = torch.zeros(5), torch.zeros(5), torch.zeros(2)
    for batch in batches:
        params, target = model.predict(batch.segment), batch.target
        level = 20 * target.noise.clamp_min(1e-9).log10()
        difference = 20 * (params.noise.clamp_min(1e-6) / target.noise.clamp_min(1e-6)).log10()
        for i in range(5):
            group = (target.envelope[..., None] > 1e-3) & (level >= LEVELS[i]) & (level < LEVELS[i + 1])
            count[i] += group.sum().cpu()
            error[i] += difference[group].sum().cpu()
        for i, p in enumerate((params, target)):
            power[i] += (p.noise * p.envelope[..., None]).square().sum().cpu()
    return (error / count.clamp_min(1)).tolist(), float(10 * (power[0] / power[1]).log10())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/instrument_v3/final"))
    parser.add_argument("--val-velocity", type=int, default=48, help="must match the runs")
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dataset = NoteDataset("data/synthetic_001", (args.val_velocity,))
    val = dataset.splits["val"]
    dataset.splits["seen"] = [n for n in val if n["velocity"] != args.val_velocity]
    dataset.splits["unseen"] = [n for n in val if n["velocity"] == args.val_velocity]
    splits = {s: dataset.full_notes(s, 8, args.device)
              for s in ("seen", "unseen", "test_pitch", "test_velocity")}
    print(f"harmonic error, dB / energy distance; noise bias by true level {LEVELS} dB on test_pitch")
    for kind in MODEL_KINDS:
        for seed in range(3):
            model, _ = load_instrument(args.runs / f"{kind}-s{seed}" / f"{args.checkpoint}.pt", args.device)
            scores = {s: evaluate(lambda b: model.predict(b.segment), batches, dataset.synth)
                      for s, batches in splits.items()}
            bias, total = noise_bias(model, splits["test_pitch"])
            print(f"{kind}-s{seed:<3}", *(f"{s} {v['harmonic_db']:.2f}/{v['energy_distance']:.3f}"
                                          for s, v in scores.items()),
                  "| noise", *(f"{b:+.1f}" for b in bias), f"total {total:+.1f}", flush=True)


if __name__ == "__main__":
    main()
