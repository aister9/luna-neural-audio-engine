"""Phase 4 comparison. Stages: `speed` (run alone), `sweep` (1000-step runs), `report`."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

from lnae.audio.plots import plot_audio
from lnae.audio.wav import write_wav
from lnae.config import load_config
from lnae.datasets.synthetic import NoteDataset, note_segment
from lnae.dsp import white_noise
from lnae.environment import gpu_load
from lnae.models import MODEL_KINDS, count_parameters
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.training.losses import multi_resolution_stft_loss
from lnae.training.metrics import evaluate, oracle
from lnae.training.speed import median_ms, peak_mib
from lnae.training.trainer import TrainConfig, load_instrument

LEARNING_RATES = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
SEEDS = (0, 1, 2)


def speed(config: TrainConfig, out: Path) -> None:
    """Training step on a real batch, and rendering a 2 s note. Interleaved rounds spread
    any drift in background GPU load evenly over the models."""
    dataset = NoteDataset(config.data)
    synth = dataset.synth
    batch = dataset.training_batch(config.batch_size, config.segment_seconds, 0, 0, "cuda")
    note = note_segment([{"pitch": 60, "velocity": 100, "duration": 1.7}], torch.tensor([0]), 501)
    results: dict = {"gpu_load_before": gpu_load(), "models": {}}
    samples: dict = {k: {"train_step_ms": [], "render_2s_gpu_ms": [], "render_2s_cpu_ms": [],
                         "network_2s_gpu_ms": []} for k in MODEL_KINDS}
    for _ in range(3):
        for kind in MODEL_KINDS:
            model = HarmonicNoiseInstrument(ModelConfig(kind=kind), synth, 0).cuda()
            optimizer = torch.optim.AdamW(model.parameters())
            noise = white_noise(*batch.audio.shape, torch.Generator().manual_seed(0), "cuda")

            def train_step() -> None:
                optimizer.zero_grad(set_to_none=True)
                multi_resolution_stft_loss(model(batch.segment, noise), batch.audio).backward()
                optimizer.step()

            row = samples[kind]
            row["train_step_ms"].append(median_ms(train_step, "cuda", repeats=30))
            results["models"][kind] = {
                "parameters": count_parameters(model), "peak_train_vram_mib": peak_mib(train_step)}
            for device in ("cuda", "cpu"):
                model.to(device)
                segment = note.to(device)
                source = white_noise(1, 500 * synth.hop, torch.Generator().manual_seed(0), device)
                with torch.no_grad():
                    name = "gpu" if device == "cuda" else "cpu"
                    row[f"render_2s_{name}_ms"].append(
                        median_ms(lambda: model(segment, source), device, 3, 15))
                    if device == "cuda":
                        row["network_2s_gpu_ms"].append(
                            median_ms(lambda: model.predict(segment), device, 3, 15))
    for kind, row in samples.items():
        results["models"][kind] |= {key: statistics.median(v) for key, v in row.items()}
    results["gpu_load_after"] = gpu_load()
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def run_name(kind: str, lr: float, seed: int) -> str:
    return f"{kind}-lr{lr:g}-s{seed}"


def best_lr(out: Path, kind: str) -> float:
    """Learning rate with the lowest validation MR-STFT for the first seed."""
    def score(lr: float) -> float:
        path = out / run_name(kind, lr, SEEDS[0]) / "summary.json"
        return json.loads(path.read_text())["best_val_mrstft"]

    return min(LEARNING_RATES, key=score)


def sweep(args: argparse.Namespace) -> None:
    """All learning rates at one seed, then more seeds at each model's best rate."""
    def run(jobs: list[tuple[str, float, int]]) -> None:
        for i in range(0, len(jobs), args.parallel):
            running = [
                subprocess.Popen([
                    sys.executable, "scripts/train.py", "--config", args.config, "--kind", kind,
                    "--lr", str(lr), "--seed", str(seed), "--steps", str(args.steps),
                    "--out", str(args.out / run_name(kind, lr, seed))])
                for kind, lr, seed in jobs[i : i + args.parallel]
            ]
            if any([process.wait() for process in running]):
                raise SystemExit("a training run failed")

    run([(kind, lr, SEEDS[0]) for lr in LEARNING_RATES for kind in MODEL_KINDS])
    run([(kind, best_lr(args.out, kind), seed) for seed in SEEDS[1:] for kind in MODEL_KINDS])


def report(config: TrainConfig, out: Path, device: str) -> None:
    dataset = NoteDataset(config.data)
    splits = {s: dataset.full_notes(s, 8, device) for s in ("val", "test_pitch", "test_velocity")}
    results: dict = {"oracle": {s: oracle(dataset, b) for s, b in splits.items()}}
    demo = next(b for b in splits["test_pitch"] if b.audio.shape[1] > 30000)
    signals = {"reference": demo.audio[3]}
    for kind in MODEL_KINDS:
        lr = best_lr(out, kind)
        runs: dict = {s: [] for s in splits}
        for seed in SEEDS:
            model, _ = load_instrument(out / run_name(kind, lr, seed) / "best.pt", device)
            for split, batches in splits.items():
                runs[split].append(evaluate(lambda b: model.predict(b.segment), batches, dataset.synth))
            if seed == SEEDS[0]:
                noise = white_noise(*demo.audio.shape, torch.Generator().manual_seed(1), device)
                with torch.no_grad():
                    signals[kind] = model(demo.segment, noise)[3]
        results[kind] = {"learning_rate": lr, **{
            split: {metric: {"mean": statistics.mean(r[metric] for r in rows),
                             "min": min(r[metric] for r in rows), "max": max(r[metric] for r in rows)}
                    for metric in rows[0]}
            for split, rows in runs.items()}}
    for name, signal in signals.items():
        write_wav(out / "audio" / f"{name}.wav", signal, dataset.synth.sample_rate)
    plot_audio(out / "comparison.png", signals, dataset.synth.sample_rate)
    pitch, velocity = float(demo.segment.pitch[3]), float(demo.segment.velocity[3])
    results["demo_note"] = {"pitch": pitch, "velocity": velocity, "split": "test_pitch"}
    (out / "report.json").write_text(json.dumps(results, indent=2))
    for split in splits:
        print(f"\n{split}: oracle MR-STFT {results['oracle'][split]['mrstft']:.4f}")
        for kind in MODEL_KINDS:
            cells = "  ".join(f"{m}={v['mean']:.4f} [{v['min']:.4f},{v['max']:.4f}]"
                              for m, v in results[kind][split].items())
            print(f"  {kind:<12} lr={results[kind]['learning_rate']:g}  {cells}")
    print("demo note:", results["demo_note"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["speed", "sweep", "report"])
    parser.add_argument("--config", default="configs/instrument.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/instrument_1000"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config, TrainConfig)
    if args.stage == "speed":
        speed(config, args.out)
    elif args.stage == "sweep":
        sweep(args)
    else:
        report(config, args.out, args.device)


if __name__ == "__main__":
    main()
