"""Play a MIDI file on a trained instrument, with synthesised drums on channel 10."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from lnae.audio.wav import write_wav
from lnae.dsp import Channel, master, mix_down
from lnae.performance.midi import DRUM_CHANNEL, read_midi
from lnae.performance.performer import DrumKit, Performer, Style
from lnae.training.trainer import load_instrument


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("--instrument", type=Path, default=Path("runs/reed_play/last.pt"))
    parser.add_argument("--out", type=Path, help="default: runs/songs/<name of the MIDI file>.wav")
    parser.add_argument("--loudness", type=float, default=-14.0, help="of the loudest 3 s, dB RMS")
    parser.add_argument("--reverb", type=float, default=0.2, help="0 to 1")
    parser.add_argument("--dynamics", type=float, default=2.0,
                        help="loudness is (velocity / 127) ** this; 0 if the instrument has its own")
    parser.add_argument("--decays", action="store_true", help="for plucked and struck instruments")
    parser.add_argument("--legato", action="store_true", help="join single notes that touch")
    parser.add_argument("--vibrato", type=float, default=0.0, help="cents, about 15 for winds and strings")
    parser.add_argument("--no-drums", action="store_true")
    parser.add_argument("--transpose", type=int, default=0, help="semitones")
    parser.add_argument("--channels", type=int, nargs="*", help="play only these (1 to 16)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    notes = read_midi(args.midi)
    drums = [] if args.no_drums else [n for n in notes if n.channel == DRUM_CHANNEL
                                      and (not args.channels or DRUM_CHANNEL + 1 in args.channels)]
    notes = [
        type(n)(n.start, n.duration, n.pitch + args.transpose, n.velocity, n.channel) for n in notes
        if n.channel != DRUM_CHANNEL and (not args.channels or n.channel + 1 in args.channels)
    ]
    if not notes and not drums:
        parser.error("no notes to play")
    model, _ = load_instrument(args.instrument, args.device)
    low, high = model.config.pitch_range
    outside = sum(not low <= n.pitch <= high for n in notes)
    if outside:
        print(f"warning: {outside} of {len(notes)} notes are outside the recorded range "
              f"{low:g}-{high:g}; they use the nearest recorded tone (try --transpose)")

    clock = time.perf_counter()
    rate = model.synth.sample_rate
    voice = Performer(model, dynamics=args.dynamics, decays=args.decays).perform(
        notes, style=Style(args.legato, args.vibrato, 1.2, 0.5, 1.0))
    beat = DrumKit(rate).perform(drums)
    mix = mix_down([Channel(voice, reverb=args.reverb), Channel(beat, reverb=args.reverb / 2)], rate)
    audio = master(mix, rate, args.loudness)[0]
    taken = time.perf_counter() - clock
    out = args.out or Path("runs/songs") / f"{args.midi.stem}.wav"
    write_wav(out, audio, rate)
    seconds = audio.shape[1] / rate
    print(f"wrote {out}: {len(notes)} notes, {len(drums)} drum hits, {seconds:.1f} s, peak {audio.abs().max():.2f}, "
          f"rendered in {taken:.1f} s on {args.device}")


if __name__ == "__main__":
    main()
