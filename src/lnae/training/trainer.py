"""Phase 4: train a neural instrument through the DSP engine."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from lnae.config import from_dict
from lnae.datasets.provenance import check_purpose
from lnae.datasets.synthetic import NoteDataset
from lnae.dsp import SynthConfig, swap_noise, white_noise
from lnae.environment import gpu_load
from lnae.models import count_parameters
from lnae.models.instrument import HarmonicNoiseInstrument, ModelConfig
from lnae.training.losses import (
    FFT_SIZES,
    attack_weights,
    envelope_loss,
    harmonic_loss,
    multi_resolution_stft_loss,
    noise_loss,
    spectral_energy_distance,
)
from lnae.training.metrics import evaluate


@dataclass(frozen=True)
class TrainConfig:
    data: str = "data/synthetic_001"
    purpose: str = "research"
    model: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 0
    steps: int = 1000
    batch_size: int = 4
    segment_seconds: float = 1.0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # Also the validation metric that picks best.pt. "mrstft" makes noise too quiet (E3).
    spectral_loss: str = "mrstft"  # or "energy_distance"
    # A window shorter than two periods of a note compares harmonic phases, which the engine
    # does not model. Recordings of low notes need 512 or more.
    fft_sizes: tuple[int, ...] = FFT_SIZES
    val_velocities: tuple[int, ...] = ()  # moved from training to validation
    # Train on every note, for an instrument to play. Validation then uses notes seen in training.
    all_notes: bool = False
    stft_weight: float = 1.0
    harmonic_weight: float = 1.0
    envelope_weight: float = 1.0
    noise_weight: float = 0.0  # E1 to E5 learned noise only through the audio
    attack_weight: float = 1.0  # envelope-loss weight of the first 100 ms of a note
    onset_fraction: float = 0.0  # share of segments forced to start at the note onset
    lr_schedule: str = "constant"  # or "cosine": decay to zero over `steps`
    val_every: int = 100
    val_notes: int = 0  # validate on this many notes, evenly spaced; 0 means all
    patience: int = 10  # validations without improvement before stopping


def save_atomic(state: dict[str, Any], path: Path) -> None:
    """Write then rename, so an interrupted save never corrupts the previous checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_instrument(path: str | Path, device: str = "cpu") -> tuple[HarmonicNoiseInstrument, dict]:
    """Rebuild an instrument from its checkpoint alone; also returns the checkpoint."""
    state = torch.load(path, map_location=device, weights_only=True)
    config = from_dict(TrainConfig, state["config"])
    model = HarmonicNoiseInstrument(config.model, SynthConfig(**state["synth"]), config.seed)
    model.load_state_dict(state["model"])
    if "noise_repair" in state:
        model.noise_repair = state["noise_repair"].float()
    if state.get("motion"):  # used on the CPU, where chance is drawn
        model.motion = {key: value.cpu() for key, value in state["motion"].items()}
    return model.to(device).eval(), state


def train(
    config: TrainConfig, dataset: NoteDataset, out: Path, device: str, resume: bool = False,
    pace: Callable[[], None] | None = None
) -> dict[str, Any]:
    """Train and return a summary. Batches and noise depend only on (seed, step), so a
    resumed run sees exactly the data an uninterrupted one would."""
    check_purpose(config.purpose, [dataset.provenance])
    if config.lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown lr_schedule: {config.lr_schedule!r}")
    if config.spectral_loss not in ("mrstft", "energy_distance"):
        raise ValueError(f"unknown spectral_loss: {config.spectral_loss!r}")
    if dataset.val_velocities != config.val_velocities:
        raise ValueError("the dataset was loaded with different val_velocities")
    if dataset.all_notes != config.all_notes:
        raise ValueError("the dataset was loaded with a different all_notes")
    out.mkdir(parents=True, exist_ok=True)
    model = HarmonicNoiseInstrument(config.model, dataset.synth, config.seed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    step, best, stale, seconds, history = 0, float("inf"), 0, 0.0, []
    if resume:
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        saved = dict(state["config"])
        if config.lr_schedule == "constant":
            saved["steps"] = config.steps  # extending a cosine run would change its schedule
        if from_dict(TrainConfig, saved) != config:
            raise ValueError("cannot resume: the configuration differs from the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, stale = state["step"], state["best_val"], state["stale"]
        seconds, history = state["seconds"], state["history"]

    def checkpoint(name: str) -> None:
        save_atomic({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
            "best_val": best, "stale": stale, "seconds": seconds, "history": history,
            "config": asdict(config), "synth": asdict(dataset.synth),
            "provenance": asdict(dataset.provenance),
        }, out / name)

    # Eight 4 s notes at 16 kHz take 2 GB to synthesise. Longer notes go in smaller batches: a full
    # GPU is paged by Windows, which slows everything after it.
    longest = max((len(note["audio"]) for note in dataset.splits["val"]), default=1)
    together = min(8, max(1, 8 * 64_000 // longest))
    val_batches = dataset.full_notes("val", together, device, config.val_notes)
    load, peak, stopped = gpu_load(), 0.0, False
    first_step = step
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    while step < config.steps and not stopped:
        if config.lr_schedule == "cosine":
            scale = 0.5 * (1 + math.cos(math.pi * step / config.steps))
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate * scale
        batch = dataset.training_batch(
            config.batch_size, config.segment_seconds, config.seed, step, device, config.onset_fraction
        )
        generator = torch.Generator().manual_seed(config.seed * 7_000_003 + step)
        noise = white_noise(*batch.audio.shape, generator, device)
        params = model.predict(batch.segment)
        audio = model.render(params, batch.segment, noise)
        if config.spectral_loss == "energy_distance":
            other = swap_noise(audio, params, noise, white_noise(*batch.audio.shape, generator, device))
            spectral = spectral_energy_distance(
                audio, other, batch.audio, fft_sizes=config.fft_sizes
            )
        else:
            spectral = multi_resolution_stft_loss(audio, batch.audio, fft_sizes=config.fft_sizes)
        parts = {
            "stft": spectral,
            "harmonic": harmonic_loss(params, batch.target, dataset.synth, batch.reliable),
            "envelope": envelope_loss(
                params, batch.target,
                attack_weights(batch.segment.times(dataset.synth.control_rate), config.attack_weight),
            ),
        }
        if config.noise_weight:
            parts["noise"] = noise_loss(params, batch.target)
        loss = (config.stft_weight * parts["stft"] + config.harmonic_weight * parts["harmonic"]
                + config.envelope_weight * parts["envelope"]
                + config.noise_weight * parts.get("noise", 0.0))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        optimizer.step()
        step += 1
        if pace:
            pace()

        if step % config.val_every == 0 or step == config.steps:
            row = {"step": step, "loss": loss.item(), **{k: v.item() for k, v in parts.items()}}
            seconds += time.perf_counter() - clock  # validation is not training time
            if device == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
            metrics = evaluate(lambda b: model.predict(b.segment), val_batches, dataset.synth, config.fft_sizes)
            history.append({**row, "seconds": seconds, **{f"val_{k}": v for k, v in metrics.items()}})
            score = metrics[config.spectral_loss]
            improved = score < best
            best, stale = (score, 0) if improved else (best, stale + 1)
            if improved:
                checkpoint("best.pt")
            checkpoint("last.pt")
            stopped = stale >= config.patience
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            clock = time.perf_counter()

    summary = {
        "kind": config.model.kind, "parameters": count_parameters(model), "seed": config.seed,
        "learning_rate": config.learning_rate, "steps": step, "first_step": first_step,
        "early_stopped": stopped, f"best_val_{config.spectral_loss}": best, "train_seconds": seconds,
        "steps_per_second": step / seconds if seconds else None,
        "audio_seconds_per_second": step * config.batch_size * config.segment_seconds / seconds
        if seconds else None,
        "peak_vram_mib": peak or None, "gpu_load_before": load, "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
