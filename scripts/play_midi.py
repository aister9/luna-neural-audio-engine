"""Play a MIDI file on a trained instrument and write a WAV."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from lnae.audio.wav import write_wav
from lnae.performance.midi import DRUM_CHANNEL, read_midi
from lnae.performance.performer import Performer
from lnae.training.trainer import load_instrument


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("--instrument", type=Path, default=Path("runs/reed_play/last.pt"))
    parser.add_argument("--out", type=Path, help="default: runs/songs/<name of the MIDI file>.wav")
    parser.add_argument("--gain", type=float, default=0.5, help="level of the whole song")
    parser.add_argument("--dynamics", type=float, default=2.0,
                        help="loudness is (velocity / 127) ** this; 0 if the instrument has its own")
    parser.add_argument("--transpose", type=int, default=0, help="semitones")
    parser.add_argument("--channels", type=int, nargs="*", help="play only these (1 to 16)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    notes = read_midi(args.midi)
    drums = sum(n.channel == DRUM_CHANNEL for n in notes)
    notes = [
        type(n)(n.start, n.duration, n.pitch + args.transpose, n.velocity, n.channel) for n in notes
        if n.channel != DRUM_CHANNEL and (not args.channels or n.channel + 1 in args.channels)
    ]
    if drums:
        print(f"skipped {drums} drum notes (channel 10)")
    if not notes:
        parser.error("no notes to play")
    model, _ = load_instrument(args.instrument, args.device)
    low, high = model.config.pitch_range
    outside = sum(not low <= n.pitch <= high for n in notes)
    if outside:
        print(f"warning: {outside} of {len(notes)} notes are outside the recorded range "
              f"{low:g}-{high:g}; they use the nearest recorded tone (try --transpose)")

    clock = time.perf_counter()
    audio = Performer(model, dynamics=args.dynamics).perform(notes) * args.gain
    taken = time.perf_counter() - clock
    peak = float(audio.abs().max())
    if peak > 1:  # one gain for the whole song keeps the balance between notes
        audio = audio * (0.98 / peak)
        print(f"lowered the whole song by {peak / 0.98:.2f}x to avoid clipping "
              f"(same as --gain {args.gain * 0.98 / peak:.3f})")
    out = args.out or Path("runs/songs") / f"{args.midi.stem}.wav"
    write_wav(out, audio, model.synth.sample_rate)
    seconds = len(audio) / model.synth.sample_rate
    print(f"wrote {out}: {len(notes)} notes, {seconds:.1f} s, peak {audio.abs().max():.2f}, "
          f"rendered in {taken:.1f} s on {args.device}")


if __name__ == "__main__":
    main()
