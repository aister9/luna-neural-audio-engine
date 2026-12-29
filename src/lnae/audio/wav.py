"""Mono and stereo 16-bit PCM WAV via the standard library."""

from __future__ import annotations

import warnings
import wave
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def write_wav(path: str | Path, audio: Tensor, sample_rate: int) -> int:
    """Write [T] or [2, T] samples and return how many clipped.

    Audio is deliberately not normalised, so relative note levels survive. Out-of-range
    samples clip with a warning; lower the synthesis gain to fix that.
    """
    audio = audio.detach().cpu()
    if audio.dim() != 1 and audio.shape[0] != 2:
        raise ValueError(f"expected mono [T] or stereo [2, T], got shape {tuple(audio.shape)}")
    pieces = audio.split(2**17, -1)  # converted one by one, so the file costs no second copy of the song
    if not all(piece.isfinite().all() for piece in pieces):
        raise ValueError("audio contains NaN or infinity")
    clipped = sum(int((piece.abs() > 1).sum()) for piece in pieces)
    if clipped:
        warnings.warn(f"{path}: {clipped} samples clipped", stacklevel=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(audio.dim())
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        for piece in pieces:
            samples = piece.double().numpy().T
            handle.writeframes(np.round(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return clipped


def read_wav(path: str | Path, channels: int = 1) -> tuple[Tensor, int]:
    """Samples as [T], or [2, T] with `channels=2`. Any other channel count is an error."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != channels or handle.getsampwidth() != 2:
            raise ValueError(f"{path}: expected {channels}-channel 16-bit PCM")
        data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        samples = torch.from_numpy(data.astype(np.float32) / 32767)
        return samples if channels == 1 else samples.view(-1, channels).T, handle.getframerate()


def read_pcm(path: str | Path, stereo: bool = False) -> tuple[Tensor, int]:
    """16 or 24 bit WAV with any number of channels, mixed to mono [T], or [2, T] of its first two if `stereo`."""
    with wave.open(str(path), "rb") as handle:
        channels, width, rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.uint8)
    if width not in (2, 3):
        raise ValueError(f"{path}: expected 16 or 24 bit PCM")
    raw = raw[: len(raw) // (width * channels) * width * channels].reshape(-1, width)
    whole = np.zeros((len(raw), 4), np.uint8)
    whole[:, 4 - width :] = raw
    samples = whole.view("<i4").reshape(-1, channels) / 2**31
    if stereo:
        return torch.from_numpy(samples[:, [0, min(1, channels - 1)]].T.astype(np.float32)), rate
    return torch.from_numpy(samples.mean(1).astype(np.float32)), rate
