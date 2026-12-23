"""Waveform and spectrogram figures."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import Tensor


def spectrogram_db(audio: Tensor, n_fft: int = 1024, hop: int = 128) -> Tensor:
    """[T] -> [bins, frames] in dB, scaled so a sine of amplitude 1 reads about 0 dB."""
    window = torch.hann_window(n_fft, device=audio.device)
    spec = torch.stft(audio, n_fft, hop, window=window, return_complex=True).abs()
    return 20 * torch.log10(spec * 2 / window.sum() + 1e-5)


def plot_audio(
    path: str | Path, signals: Mapping[str, Tensor], sample_rate: int, zoom_seconds: float = 0.02
) -> None:
    """One row per signal: full waveform, a short zoom from the middle, and spectrogram."""
    fig, axes = plt.subplots(
        len(signals), 3, figsize=(13, 2.6 * len(signals)), squeeze=False, layout="constrained"
    )
    for row, (name, audio) in zip(axes, signals.items(), strict=True):
        audio = audio.detach().cpu().float()
        time, wave = (torch.arange(len(audio)) / sample_rate).numpy(), audio.numpy()
        row[0].plot(time, wave, linewidth=0.5)
        row[0].set(title=f"{name}: waveform", xlabel="time (s)", ylabel="amplitude")
        start = len(audio) // 3
        zoom = slice(start, start + int(zoom_seconds * sample_rate))
        row[1].plot(time[zoom] * 1000, wave[zoom], linewidth=1)
        row[1].set(title="zoom", xlabel="time (ms)")
        image = row[2].imshow(
            spectrogram_db(audio).numpy(),
            origin="lower",
            aspect="auto",
            extent=(0, len(audio) / sample_rate, 0, sample_rate / 2000),
            vmin=-90,
            vmax=0,
            cmap="magma",
        )
        row[2].set(title="spectrogram", xlabel="time (s)", ylabel="kHz")
        fig.colorbar(image, ax=row[2], label="dB")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
