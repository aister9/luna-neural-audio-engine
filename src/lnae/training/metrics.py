"""Evaluation on complete notes."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from lnae.datasets.synthetic import Batch, NoteDataset
from lnae.dsp import SynthConfig, SynthParams, nyquist_mask, swap_noise, synthesize, white_noise
from lnae.training.losses import (
    FFT_SIZES,
    envelope_loss,
    multi_resolution_stft_loss,
    spectral_energy_distance,
)

EVAL_NOISE_SEED = 777
ATTACK_SECONDS = 0.1


def db_error(prediction: Tensor, target: Tensor, mask: Tensor, signed: bool = False) -> Tensor:
    """Mean dB error where the target is audible (above -80 dB); absolute unless `signed`."""
    mask = mask * (target > 1e-4)
    error = 20 * (prediction.clamp_min(1e-6).log10() - target.clamp_min(1e-6).log10())
    error = error if signed else error.abs()
    return (error * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def evaluate(
    predict: Callable[[Batch], SynthParams], batches: list[Batch], synth: SynthConfig,
    fft_sizes: tuple[int, ...] = FFT_SIZES,
) -> dict[str, float]:
    """Note-weighted mean metrics. Every model hears the same evaluation noise."""
    totals: dict[str, float] = {}
    count = 0
    attack = round(ATTACK_SECONDS * synth.control_rate)
    generator = torch.Generator().manual_seed(EVAL_NOISE_SEED)
    second = torch.Generator().manual_seed(EVAL_NOISE_SEED + 1)
    for batch in batches:
        params, target = predict(batch), batch.target
        noise = white_noise(*batch.audio.shape, generator, batch.audio.device)
        audio, _ = synthesize(params, noise, synth, batch.segment.initial_state(synth))
        other = swap_noise(
            audio, params, noise, white_noise(*batch.audio.shape, second, batch.audio.device)
        )
        audible = target.envelope.unsqueeze(-1) > 1e-3
        mask = nyquist_mask(target.f0, synth.n_harmonics, synth.sample_rate) * audible
        if batch.reliable is not None:
            mask = mask * batch.reliable
        values = {
            "mrstft": multi_resolution_stft_loss(audio, batch.audio, fft_sizes=fft_sizes),
            # Unlike mrstft, lowest at the true noise level.
            "energy_distance": spectral_energy_distance(
                audio, other, batch.audio, fft_sizes=fft_sizes
            ),
            "harmonic_db": db_error(params.harmonics, target.harmonics, mask),
            "noise_db": db_error(params.noise, target.noise, audible.float()),
            # Negative means too quiet.
            "noise_bias_db": db_error(params.noise, target.noise, audible.float(), signed=True),
            "envelope_mae": envelope_loss(params, target),
            # Whole notes start at their onset, so the first frames are the attack.
            "attack_mae": (params.envelope - target.envelope)[:, :attack].abs().mean(),
        }
        size = len(audio)
        count += size
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value) * size
    return {key: value / count for key, value in totals.items()}


def oracle(
    dataset: NoteDataset, batches: list[Batch], fft_sizes: tuple[int, ...] = FFT_SIZES
) -> dict[str, float]:
    """Score of the true parameters. Its MR-STFT comes from unpredictable noise.

    It is a reference, not a floor: quieter noise than the truth scores better (E3).
    """
    return evaluate(lambda batch: batch.target, batches, dataset.synth, fft_sizes)
