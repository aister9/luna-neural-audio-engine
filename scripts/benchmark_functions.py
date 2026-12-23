"""Phase 2 comparison. Stages: `speed` (run alone), `fit --kind K --signal S` (parallel-safe), `report`."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lnae.config import load_config
from lnae.datasets.functions import SIGNALS
from lnae.environment import gpu_load
from lnae.models import MODEL_KINDS, count_parameters
from lnae.training.function_approximation import FunctionConfig, fit
from lnae.training.speed import median_ms, peak_mib


def speed(config: FunctionConfig, out: Path) -> None:
    results = {"gpu_load_before": gpu_load(), "models": {}}
    for kind in MODEL_KINDS:
        model = config.build(kind, 0).cuda()
        optimizer = torch.optim.AdamW(model.parameters())
        x = torch.rand(config.n_points, 1, device="cuda")
        big = torch.rand(65536, 1, device="cuda")

        def train_step() -> None:
            optimizer.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            optimizer.step()

        @torch.no_grad()
        def infer() -> None:
            model(big)

        train_ms, infer_ms = median_ms(train_step, "cuda"), median_ms(infer, "cuda")
        results["models"][kind] = {
            "parameters": count_parameters(model),
            "train_step_ms": train_ms,
            "inference_mpoints_per_s": 65536 / infer_ms / 1000,
            "peak_train_mib": peak_mib(train_step),
        }
        del model, optimizer
    (out / "speed.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def fit_all(config: FunctionConfig, out: Path, kind: str, signal: str, device: str) -> None:
    rows = []
    for lr in config.learning_rates:
        for seed in config.seeds:
            model, metrics = fit(config, kind, signal, lr, seed, device)
            rows.append({"kind": kind, "signal": signal, "lr": lr, "seed": seed, **metrics})
            if seed == config.seeds[0]:
                path = out / "checkpoints" / f"{kind}-{signal}-{lr:g}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), path)
    (out / f"fit-{kind}-{signal}.json").write_text(json.dumps(rows, indent=2))
    print(f"{kind}/{signal}: {len(rows)} fits on {device}")


def report(config: FunctionConfig, out: Path) -> None:
    summary = {}
    fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(10, 2.3 * len(SIGNALS)), layout="constrained")
    t = torch.linspace(0, 1, 2000).unsqueeze(1)
    for axis, (signal, function) in zip(axes, SIGNALS.items(), strict=True):
        axis.plot(t, function(t), color="black", linewidth=2.5, alpha=0.3, label="target")
        for kind in MODEL_KINDS:
            rows = json.loads((out / f"fit-{kind}-{signal}.json").read_text())
            by_lr = {lr: [r for r in rows if r["lr"] == lr] for lr in config.learning_rates}
            lr = min(by_lr, key=lambda v: statistics.mean(r["val_nrmse"] for r in by_lr[v]))
            errors = [r["test_nrmse"] for r in by_lr[lr]]
            summary[f"{signal}/{kind}"] = {
                "lr": lr, "test_nrmse_mean": statistics.mean(errors),
                "test_nrmse_min": min(errors), "test_nrmse_max": max(errors),
            }
            print(f"{signal:<24}{kind:<12} lr={lr:<6g} test NRMSE {statistics.mean(errors):.2e}"
                  f"  [{min(errors):.2e}, {max(errors):.2e}]")
            model = config.build(kind, config.seeds[0])
            state = torch.load(out / "checkpoints" / f"{kind}-{signal}-{lr:g}.pt",
                               map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            with torch.no_grad():
                axis.plot(t, model(t), linewidth=0.9, label=kind)
        axis.set_title(signal)
    axes[0].legend(ncols=4, fontsize=8)
    fig.savefig(out / "fits.png", dpi=110)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["speed", "fit", "report"])
    parser.add_argument("--kind", choices=MODEL_KINDS)
    parser.add_argument("--signal", choices=list(SIGNALS))
    parser.add_argument("--config", default="configs/function_approximation.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/function_approximation"))
    parser.add_argument("--device", default="cpu", help="for fit; the nets are tiny, CPU is fine")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = load_config(args.config, FunctionConfig)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "speed":
        speed(config, args.out)
    elif args.stage == "report":
        report(config, args.out)
    elif args.kind and args.signal:
        fit_all(config, args.out, args.kind, args.signal, args.device)
    else:
        parser.error("fit needs --kind and --signal")


if __name__ == "__main__":
    main()
