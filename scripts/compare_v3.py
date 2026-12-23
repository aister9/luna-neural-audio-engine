"""Phase 4, third round (E4). Stages: tune, final, report. Finished runs are skipped.

Tuning is a local search under one rule for all models: start from 8 settings, then try the
neighbours of the best one until it beats them all, or MAX_RUNS is reached.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import torch
from compare_v2 import SEEDS, Settings, report, run, summary

from lnae.models import MODEL_KINDS

CONFIG = "configs/instrument_v3.yaml"
PARAMETERS = 471_598  # as in E2 and E3
MAX_RUNS = 24
LADDERS: dict[str, tuple] = {
    "learning_rate": (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2),
    "order": (1, 2, 4, 8, 16),
    "init_decay": (1.0, 2.0, 3.0, 4.0, 6.0),
    "omega": (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0),
    "hidden_layers": (1, 2, 3, 4, 5, 6),
}
KNOBS = {"fourier_kan": ("order", "init_decay", "learning_rate"),
         "mlp": ("hidden_layers", "learning_rate"), "siren": ("omega", "learning_rate")}
START = {"fourier_kan": ((2, 4), (2.0, 3.0), (3e-4, 1e-3)),
         "mlp": ((2, 3, 4, 5), (3e-3, 1e-2)), "siren": ((2.0, 3.0, 5.0, 10.0), (3e-4, 1e-3))}
Point = tuple  # one value per knob


def kan_width(order: int, hidden_layers: int, outputs: int = 98) -> int:
    """FourierKAN width nearest PARAMETERS; `build_matched` sizes the baselines from it."""

    def count(w: int) -> int:
        edges = 4 * w + (hidden_layers - 1) * w * w + w * outputs
        return 2 * order * edges + hidden_layers * w + outputs

    return min(range(4, 3000), key=lambda w: abs(count(w) - PARAMETERS))


def settings(kind: str, point: Point, outputs: int = 98) -> Settings:
    knobs = dict(zip(KNOBS[kind], point, strict=True))
    order, layers = knobs.get("order", 1), knobs.get("hidden_layers", 3)
    model = {k: v for k, v in knobs.items() if k != "learning_rate"}
    model.update(kind=kind, order=order, hidden_layers=layers, width=kan_width(order, layers, outputs))
    return {"learning_rate": knobs["learning_rate"], **{f"model.{k}": v for k, v in model.items()}}


def label(kind: str, point: Point) -> str:
    return "-".join([kind, *(f"{k.split('_')[0]}{v:g}" for k, v in zip(KNOBS[kind], point, strict=True))])


def neighbours(kind: str, point: Point) -> list[Point]:
    found = []
    for i, knob in enumerate(KNOBS[kind]):
        ladder = LADDERS[knob]
        at = ladder.index(point[i])
        found += [(*point[:i], ladder[j], *point[i + 1 :]) for j in (at - 1, at + 1)
                  if 0 <= j < len(ladder)]
    return found


def tune(out: Path, parallel: int) -> dict[str, tuple[str, Settings]]:
    """Run whatever the search still needs and return the winners."""
    def score(kind: str, point: Point) -> float:
        return summary(out / label(kind, point))["best_val_energy_distance"]

    tried = {kind: list(itertools.product(*START[kind])) for kind in MODEL_KINDS}
    pending = {kind: list(points) for kind, points in tried.items()}
    while any(pending.values()):
        run({label(k, p): settings(k, p) for k in MODEL_KINDS for p in pending[k]}, out, parallel, CONFIG)
        for kind in MODEL_KINDS:
            best = min(tried[kind], key=lambda p, k=kind: score(k, p))
            fresh = [p for p in neighbours(kind, best) if p not in tried[kind]]
            pending[kind] = fresh[: MAX_RUNS - len(tried[kind])]
            tried[kind] += pending[kind]
            print(f"{kind}: {len(tried[kind])} settings, best {label(kind, best)} "
                  f"{score(kind, best):.4f}, {len(pending[kind])} neighbours to try", flush=True)
    winners = {}
    for kind in MODEL_KINDS:
        best = min(tried[kind], key=lambda p, k=kind: score(k, p))
        winners[kind] = (label(kind, best), settings(kind, best))
    return winners


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "final", "report"])
    parser.add_argument("--out", type=Path, default=Path("runs/instrument_v3"))
    parser.add_argument("--steps", type=int, default=10000, help="length of the final runs")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    winners = tune(args.out / "tune", args.parallel)
    if args.stage == "final":
        run({f"{kind}-s{seed}": {**chosen, "seed": seed, "steps": args.steps}
             for seed in SEEDS for kind, (_, chosen) in winners.items()},
            args.out / "final", args.parallel, CONFIG)
    elif args.stage == "report":
        report(args.out, args.device, {k: name for k, (name, _) in winners.items()}, (48,))


if __name__ == "__main__":
    main()
