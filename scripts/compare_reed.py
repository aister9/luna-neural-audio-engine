"""Phase 5 (E5): compare the models on a recorded reed. Stages: tune, final, report."""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
from compare_v2 import SEEDS, Settings, run, summary
from compare_v3 import Point, label, settings

from lnae.audio.plots import plot_audio
from lnae.audio.wav import write_wav
from lnae.datasets.recorded import load_dataset
from lnae.datasets.synthetic import Batch, NoteDataset
from lnae.dsp import SynthParams, synthesize, white_noise
from lnae.models import MODEL_KINDS
from lnae.training.metrics import evaluate, oracle
from lnae.training.trainer import load_instrument

CONFIG = "configs/nsynth_reed.yaml"
DATA = "data/nsynth/prepared/reed_acoustic_011.pt"
FFT = (2048, 1024, 512)
OUTPUTS = 128 + 33 + 1
SPLITS = ("train", "val", "test_pitch", "test_velocity")
GRID = {  # eight settings per model, around the winners of E4
    "fourier_kan": ((2, 4), (3.0, 6.0), (1e-4, 3e-4)),
    "mlp": ((3, 4), (3e-4, 1e-3, 3e-3, 1e-2)),
    "siren": ((2.0, 3.0, 5.0, 10.0), (3e-4, 1e-3)),
}


def grid(kind: str) -> list[Point]:
    return list(itertools.product(*GRID[kind]))


def winners(out: Path) -> dict[str, tuple[str, Settings]]:
    best = {}
    for kind in MODEL_KINDS:
        point = min(grid(kind), key=lambda p, k=kind: summary(out / "tune" / label(k, p))[
            "best_val_energy_distance"])
        best[kind] = (label(kind, point), settings(kind, point, OUTPUTS))
    return best


def blend_neighbours(dataset: NoteDataset, device: str) -> Callable[[Batch], SynthParams]:
    """Baseline without a network: average the nearest training notes in pitch and velocity."""
    notes = {(n["pitch"], n["velocity"]): n for n in dataset.splits["train"]}
    pitches, velocities = ({key[i] for key in notes} for i in (0, 1))

    def around(value: int, known: set[int]) -> set[int]:
        if value in known:
            return {value}
        return {max(k for k in known if k < value), min(k for k in known if k > value)}

    def predict(batch: Batch) -> SynthParams:
        rows = []
        for pitch, velocity in zip(batch.segment.pitch.tolist(), batch.segment.velocity.tolist()):
            near = [notes[p, v] for p in around(int(pitch), pitches)
                    for v in around(int(velocity), velocities) if (p, v) in notes]
            rows.append({
                "envelope": torch.stack([n["envelope"] for n in near]).mean(0),
                **{key: torch.stack([n[key] for n in near]).clamp_min(1e-6).log().mean(0).exp()
                   for key in ("harmonics", "noise")}})
        stacked = {key: torch.stack([r[key] for r in rows]).to(device) for key in rows[0]}
        return SynthParams(batch.segment.f0(), stacked["harmonics"], stacked["envelope"], stacked["noise"])

    return predict


def report(out: Path, device: str) -> None:
    dataset = load_dataset(DATA)
    splits = {s: dataset.full_notes(s, 8, device) for s in SPLITS}
    blend = blend_neighbours(dataset, device)
    results: dict = {s: {"estimates": oracle(dataset, b, FFT), "blend": evaluate(blend, b, dataset.synth, FFT)}
                     for s, b in splits.items()}
    demo = next(b for b in splits["test_pitch"] if 62 in b.segment.pitch)
    row = int(((demo.segment.pitch == 62) & (demo.segment.velocity >= 100)).nonzero()[0])
    noise = white_noise(*demo.audio.shape, torch.Generator().manual_seed(1), device)

    def play(params: SynthParams) -> torch.Tensor:
        return synthesize(params, noise, dataset.synth)[0][row].cpu()

    signals = {"recording": demo.audio[row].cpu(), "resynthesis": play(demo.target), "blend": play(blend(demo))}
    for kind, checkpoint in itertools.product(MODEL_KINDS, ("best", "last")):
        runs: dict = {s: [] for s in SPLITS}
        for seed in SEEDS:
            model, _ = load_instrument(out / "final" / f"{kind}-s{seed}" / f"{checkpoint}.pt", device)
            for split, batches in splits.items():
                runs[split].append(evaluate(lambda b: model.predict(b.segment), batches, dataset.synth, FFT))
            if seed == SEEDS[0] and checkpoint == "best":
                with torch.no_grad():
                    signals[kind] = play(model.predict(demo.segment))
        for split, rows in runs.items():
            results[split][f"{kind} ({checkpoint})"] = {
                m: [statistics.mean(r[m] for r in rows), min(r[m] for r in rows), max(r[m] for r in rows)]
                for m in rows[0]}
    (out / "audio").mkdir(parents=True, exist_ok=True)
    for name, signal in signals.items():
        write_wav(out / "audio" / f"{name}.wav", signal, dataset.synth.sample_rate)
    plot_audio(out / "comparison.png", signals, dataset.synth.sample_rate)
    (out / "report.json").write_text(json.dumps(results, indent=2))
    print("chosen:", {kind: name for kind, (name, _) in winners(out).items()})
    for split in SPLITS:
        print(f"\n{split}")
        for name, metrics in results[split].items():
            print(f"  {name:<20}" + "  ".join(
                f"{m}={v:.4f}" if isinstance(v, float) else f"{m}={v[0]:.4f} [{v[1]:.4f},{v[2]:.4f}]"
                for m, v in metrics.items() if m != "mrstft"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "final", "report"])
    parser.add_argument("--out", type=Path, default=Path("runs/nsynth_reed"))
    parser.add_argument("--tune-steps", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.stage == "tune":
        run({label(k, p): {**settings(k, p, OUTPUTS), "steps": args.tune_steps}
             for k in MODEL_KINDS for p in grid(k)}, args.out / "tune", args.parallel, CONFIG)
    elif args.stage == "final":
        run({f"{kind}-s{seed}": {**chosen, "seed": seed, "steps": args.steps}
             for seed in SEEDS for kind, (_, chosen) in winners(args.out).items()},
            args.out / "final", args.parallel, CONFIG)
    else:
        report(args.out, args.device)


if __name__ == "__main__":
    main()
