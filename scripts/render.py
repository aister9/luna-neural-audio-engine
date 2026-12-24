"""Play one note on a trained instrument checkpoint and write a WAV."""

from __future__ import annotations

import argparse
from pathlib import Path

from lnae.audio.wav import write_wav
from lnae.performance.midi import MidiNote
from lnae.performance.performer import Performer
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
    audio = Performer(model).play([MidiNote(0.0, args.duration, args.pitch, args.velocity, 0)])
    write_wav(args.out, audio, model.synth.sample_rate)
    print(f"wrote {args.out} (peak {audio.abs().max():.3f})")


if __name__ == "__main__":
    main()
