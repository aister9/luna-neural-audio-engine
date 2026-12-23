"""Render demonstration WAVs and plots with the DSP engine (no neural network)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lnae.audio.plots import plot_audio
from lnae.audio.wav import write_wav
from lnae.dsp import SynthConfig, SynthParams, adsr, synthesize, waveform_amplitudes, white_noise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/dsp_demo"))
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--control-rate", type=int, default=250)
    parser.add_argument("--f0", type=float, default=220.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    n_harmonics = int(args.sample_rate / 2 / args.f0)
    config = SynthConfig(args.sample_rate, args.control_rate, n_harmonics)
    names = ["sine", "sawtooth", "square", "triangle", "harmonic_synth"]
    batch, n_frames = len(names), 2 * args.control_rate + 1
    device = torch.device(args.device)
    times = torch.arange(n_frames, device=device) / args.control_rate
    k = torch.arange(1, n_harmonics + 1, device=device)

    # Four static waveforms plus a plucked tone whose upper harmonics decay faster.
    static = torch.stack([waveform_amplitudes(n, n_harmonics, device) for n in names[:4]])
    harmonics = static.unsqueeze(1).expand(-1, n_frames, -1)
    plucked = 0.8 * k**-1.2 * torch.exp(-times.unsqueeze(-1) * 0.35 * k)
    harmonics = torch.cat([harmonics, plucked.unsqueeze(0)])
    noise = torch.zeros(batch, n_frames, config.n_noise_bands, device=device)
    noise[-1] = 0.15 * torch.exp(-times * 25).unsqueeze(-1)

    def per_note(value: float) -> torch.Tensor:
        return torch.full((batch,), value, device=device)

    envelope = adsr(times, *(per_note(v) for v in (0.01, 0.1, 0.8, 0.3, 1.6)))
    params = SynthParams(
        torch.full((batch, n_frames), args.f0, device=device), harmonics, 0.5 * envelope, noise
    )
    generator = torch.Generator().manual_seed(0)
    source = white_noise(batch, (n_frames - 1) * config.hop, generator, device)
    audio, _ = synthesize(params, source, config)

    for name, signal in zip(names, audio, strict=True):
        clipped = write_wav(args.out / f"{name}.wav", signal, args.sample_rate)
        print(f"{name:<15} peak={signal.abs().max():.3f} clipped={clipped}")
    plot_audio(args.out / "overview.png", dict(zip(names, audio, strict=True)), args.sample_rate)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
