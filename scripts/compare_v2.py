"""Phase 4, second round (E3). Stages: attack, tune, edge, final, report. Finished runs are skipped."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from lnae.audio.plots import plot_audio
from lnae.audio.wav import write_wav
from lnae.datasets.synthetic import NoteDataset
from lnae.dsp import white_noise
from lnae.models import MODEL_KINDS
from lnae.training.metrics import evaluate, oracle
from lnae.training.trainer import load_instrument

CONFIG = "configs/instrument_v2.yaml"
SEEDS = (0, 1, 2)
Settings = dict[str, object]
LINEAR_BEST = {"fourier_kan": 3e-4, "mlp": 3e-4, "siren": 1e-5}  # from E2


def attack_jobs() -> dict[str, Settings]:
    variants: dict[str, Settings] = {
        "baseline": {"onset_fraction": 0.0, "model.time_warp": 0.0, "attack_weight": 1.0},
        "onset": {"model.time_warp": 0.0, "attack_weight": 1.0},
        "onset_warp": {"attack_weight": 1.0},
        "onset_warp_weight": {},
    }
    return {f"{kind}-{name}": {"model.kind": kind, "learning_rate": LINEAR_BEST[kind], **extra}
            for name, extra in variants.items() for kind in MODEL_KINDS}


def tune_jobs() -> dict[str, Settings]:
    """Twelve settings per periodic model. The MLP has no such knob: learning rate only."""
    jobs: dict[str, Settings] = {}
    for order, width in ((4, 148), (8, 98), (16, 64)):  # widths keep about 471k parameters
        for decay in (1.0, 2.0):
            for lr in (3e-4, 1e-3):
                jobs[f"fourier_kan-k{order}-d{decay:g}-lr{lr:g}"] = {
                    "model.kind": "fourier_kan", "model.order": order, "model.width": width,
                    "model.init_decay": decay, "learning_rate": lr}
    for omega in (3.0, 10.0, 30.0):
        for lr in (1e-5, 1e-4, 3e-4, 1e-3):
            jobs[f"siren-w{omega:g}-lr{lr:g}"] = {
                "model.kind": "siren", "model.omega": omega, "learning_rate": lr}
    for lr in (1e-4, 3e-4, 1e-3, 3e-3):
        jobs[f"mlp-lr{lr:g}"] = {"model.kind": "mlp", "learning_rate": lr}
    return jobs


def edge_jobs() -> dict[str, Settings]:
    """Probes past the edges of the tuning grid. They do not affect which settings `final` uses."""
    jobs: dict[str, Settings] = {}
    for order, width, decay, lr in ((4, 148, 2.0, 1e-4), (4, 148, 3.0, 3e-4), (4, 148, 3.0, 1e-4),
                                    (2, 206, 2.0, 3e-4)):  # the last has 424k parameters, not 471k
        jobs[f"fourier_kan-k{order}-d{decay:g}-lr{lr:g}"] = {
            "model.kind": "fourier_kan", "model.order": order, "model.width": width,
            "model.init_decay": decay, "learning_rate": lr}
    for omega in (1.0, 2.0):
        for lr in (3e-4, 1e-3):
            jobs[f"siren-w{omega:g}-lr{lr:g}"] = {
                "model.kind": "siren", "model.omega": omega, "learning_rate": lr}
    for lr in (6e-3, 1e-2, 3e-2):
        jobs[f"mlp-lr{lr:g}"] = {"model.kind": "mlp", "learning_rate": lr}
    return jobs


def summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text())


def winners(out: Path) -> dict[str, tuple[str, Settings]]:
    jobs = tune_jobs()
    return {
        kind: min(((n, s) for n, s in jobs.items() if s["model.kind"] == kind),
                  key=lambda item: summary(out / "tune" / item[0])["best_val_mrstft"])
        for kind in MODEL_KINDS
    }


def run(jobs: dict[str, Settings], out: Path, parallel: int, config: str = CONFIG) -> None:
    def one(item: tuple[str, Settings]) -> str:
        name, settings = item
        if (out / name / "summary.json").exists():
            return f"{name}: already done"
        overrides = [f"{key}={value!r}" if isinstance(value, float) else f"{key}={value}"
                     for key, value in settings.items()]
        done = subprocess.run(
            [sys.executable, "scripts/train.py", "--config", config, "--out", str(out / name),
             *(["--resume"] if (out / name / "last.pt").exists() else []),  # interrupted earlier
             "--set", *overrides], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"{name} failed:\n{done.stderr[-2000:]}")
        return f"{name:<34} {done.stdout.strip()}"

    with ThreadPoolExecutor(parallel) as pool:
        for line in pool.map(one, jobs.items()):
            print(line, flush=True)


def report(out: Path, device: str, chosen: dict[str, str], val_velocities: tuple[int, ...] = ()) -> None:
    dataset = NoteDataset("data/synthetic_001", val_velocities)
    splits = {s: dataset.full_notes(s, 8, device) for s in ("val", "test_pitch", "test_velocity")}
    results: dict = {"oracle": {s: oracle(dataset, b) for s, b in splits.items()}}
    results["quieter_true_noise"] = {
        gain: {s: evaluate(lambda b: replace(b.target, noise=b.target.noise * gain), batches,
                           dataset.synth) for s, batches in splits.items()}
        for gain in (0.6, 0.7, 0.8, 0.9, 1.0)}
    demo = next(b for b in splits["test_pitch"] if b.audio.shape[1] > 30000)
    signals = {"reference": demo.audio[3]}
    for kind in MODEL_KINDS:
        runs: dict = {s: [] for s in splits}
        for seed in SEEDS:
            model, _ = load_instrument(out / "final" / f"{kind}-s{seed}" / "best.pt", device)
            for split, batches in splits.items():
                runs[split].append(evaluate(lambda b: model.predict(b.segment), batches, dataset.synth))
            if seed == SEEDS[0]:
                noise = white_noise(*demo.audio.shape, torch.Generator().manual_seed(1), device)
                with torch.no_grad():
                    signals[kind] = model(demo.segment, noise)[3]
        results[kind] = {"setting": chosen[kind], **{
            split: {m: {"mean": statistics.mean(r[m] for r in rows), "min": min(r[m] for r in rows),
                        "max": max(r[m] for r in rows)} for m in rows[0]}
            for split, rows in runs.items()}}
    for name, signal in signals.items():
        write_wav(out / "audio" / f"{name}.wav", signal, dataset.synth.sample_rate)
    plot_audio(out / "comparison.png", signals, dataset.synth.sample_rate)
    (out / "report.json").write_text(json.dumps(results, indent=2))
    for metric in ("mrstft", "energy_distance"):
        print(f"true parameters by noise gain, unseen pitch, {metric}:", {
            g: round(r["test_pitch"][metric], 4) for g, r in results["quieter_true_noise"].items()})
    for split in splits:
        truth = results["oracle"][split]
        print(f"\n{split}: truth mrstft {truth['mrstft']:.4f} energy {truth['energy_distance']:.4f}")
        for kind in MODEL_KINDS:
            print(f"  {kind:<12}" + "  ".join(
                f"{m}={v['mean']:.4f} [{v['min']:.4f},{v['max']:.4f}]"
                for m, v in results[kind][split].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["attack", "tune", "edge", "final", "report"])
    parser.add_argument("--out", type=Path, default=Path("runs/instrument_v2"))
    parser.add_argument("--steps", type=int, default=10000, help="length of the final runs")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.stage == "attack":
        run(attack_jobs(), args.out / "attack", args.parallel)
    elif args.stage == "tune":
        run(tune_jobs(), args.out / "tune", args.parallel)
    elif args.stage == "edge":
        run(edge_jobs(), args.out / "edge", args.parallel)
    elif args.stage == "final":
        best = winners(args.out)
        print({kind: name for kind, (name, _) in best.items()}, flush=True)
        run({f"{kind}-s{seed}": {**settings, "seed": seed, "steps": args.steps}
             for seed in SEEDS for kind, (_, settings) in best.items()},
            args.out / "final", args.parallel)
    else:
        report(args.out, args.device, {k: name for k, (name, _) in winners(args.out).items()})


if __name__ == "__main__":
    main()
