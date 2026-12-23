"""Mono 16-bit PCM WAV via the standard library."""

from __future__ import annotations

import warnings
import wave
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def write_wav(path: str | Path, audio: Tensor, sample_rate: int) -> int:
    """Write [T] samples and return how many clipped.

    Audio is deliberately not normalised, so relative note levels survive. Out-of-range
    samples clip with a warning; lower the synthesis gain to fix that.
    """
    samples = audio.detach().cpu().double().numpy()
    if samples.ndim != 1:
        raise ValueError(f"expected mono [T], got shape {samples.shape}")
    if not np.isfinite(samples).all():
        raise ValueError("audio contains NaN or infinity")
    clipped = int((np.abs(samples) > 1).sum())
    if clipped:
        warnings.warn(f"{path}: {clipped} samples clipped", stacklevel=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(np.round(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return clipped


def read_wav(path: str | Path) -> tuple[Tensor, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"{path}: only mono 16-bit PCM is supported")
        data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        return torch.from_numpy(data.astype(np.float32) / 32767), handle.getframerate()
