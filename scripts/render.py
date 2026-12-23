"""Play one note on a trained instrument checkpoint and write a WAV."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lnae.audio.wav import write_wav
from lnae.datasets.synthetic import note_segment
from lnae.dsp import white_noise
from lnae.training.trainer import load_instrument


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pitch", type=float, default=60, help="MIDI note number")
    parser.add_argument("--velocity", type=float, default=100)
    parser.add_argument("--duration", type=float, default=1.5, help="seconds until note-off")
    parser.add_argument("--out", type=Path, default=Path("runs/render.wav"))
    args = parser.parse_args()

    model, _ = load_instrument(args.checkpoint)
    low, high = model.config.pitch_range
    if not low <= args.pitch <= high:
        print(f"warning: pitch {args.pitch:g} is outside the trained range {low:g}-{high:g}")
    synth = model.synth
    seconds = args.duration + model.config.max_release
    if seconds > model.config.max_time:
        parser.error(f"note plus release must fit in {model.config.max_time:g} s")
    n_frames = round(seconds * synth.control_rate) + 1
    note = {"pitch": args.pitch, "velocity": args.velocity, "duration": args.duration}
    segment = note_segment([note], torch.tensor([0]), n_frames)
    noise = white_noise(1, (n_frames - 1) * synth.hop, torch.Generator().manual_seed(0))
    with torch.no_grad():
        audio = model(segment, noise)[0]
    write_wav(args.out, audio, synth.sample_rate)
    print(f"wrote {args.out} (peak {audio.abs().max():.3f})")


if __name__ == "__main__":
    main()
