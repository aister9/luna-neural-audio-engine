"""Train one neural instrument, or resume it with --resume."""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from lnae.config import load_config
from lnae.datasets.recorded import load_dataset
from lnae.models import MODEL_KINDS
from lnae.training.sharing import Pace, step_back
from lnae.training.trainer import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/instrument.yaml")
    parser.add_argument("--kind", choices=MODEL_KINDS)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any config field, e.g. model.order=8")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vram-gb", type=float, help="share the computer: use at most this much GPU memory")
    parser.add_argument("--gpu-share", type=float, default=0.6, help="with --vram-gb: share of the time on the GPU")
    args = parser.parse_args()
    if args.vram_gb:
        step_back(args.vram_gb)

    config = load_config(args.config, TrainConfig, args.set)
    overrides = {"steps": args.steps, "learning_rate": args.lr, "seed": args.seed}
    config = dataclasses.replace(config, **{k: v for k, v in overrides.items() if v is not None})
    if args.kind:
        config = dataclasses.replace(config, model=dataclasses.replace(config.model, kind=args.kind))
    dataset = load_dataset(config.data, config.val_velocities, config.all_notes)
    result = train(config, dataset, args.out, args.device, args.resume,
                   pace=Pace(args.gpu_share) if args.vram_gb else None)
    first, last = result["history"][0], result["history"][-1]
    metric = config.spectral_loss
    print(
        f"{result['kind']:<12} lr={result['learning_rate']:g} seed={result['seed']} "
        f"steps={result['steps']} params={result['parameters']} "
        f"{metric} {first[f'val_{metric}']:.4f}->{last[f'val_{metric}']:.4f} "
        f"best={result[f'best_val_{metric}']:.4f} "
        f"harm={last['val_harmonic_db']:.2f}dB env={last['val_envelope_mae']:.4f} "
        f"attack={last['val_attack_mae']:.4f} noise={last['val_noise_bias_db']:+.2f}dB "
        f"{result['steps_per_second']:.1f} steps/s vram={result['peak_vram_mib'] or 0:.0f}MiB"
    )


if __name__ == "__main__":
    main()
