"""44.1 kHz recordings: single notes of TinySOL and sung phrases of VocalSet.

Both become the same prepared file as NSynth instruments (`lnae.datasets.recorded`). Notes have
their natural length. A sung note cut from the middle of a phrase carries an `offset`, so the
network never takes its first frame for an onset.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.wav import read_wav
from lnae.datasets.analysis import MovingAnalyser, analyse_note, track_pitch
from lnae.datasets.provenance import Provenance
from lnae.datasets.recorded import MAX_DETUNE_CENTS, to_target
from lnae.datasets.synthetic import midi_to_hz
from lnae.dsp import SynthConfig

WIDEBAND = SynthConfig(sample_rate=44100, control_rate=252, n_harmonics=128, n_noise_bands=65)
VOWELS = ("a", "e", "i", "o", "u")
DYNAMICS = {"pp": 35, "p": 50, "mf": 75, "ff": 115}  # MIDI velocity given to each marking
DYNAMICS_CURVE = 2.0  # what `Performer` calls dynamics
NEVER = 1e3  # note-off time of a note that is cut before it ends
INSIDE = 0.5  # seconds after the onset at which a note from within a phrase is said to start


def _level(audio: Tensor, synth: SynthConfig) -> Tensor:
    """RMS in dB of 20 ms around every control frame."""
    size = 5 * synth.hop
    padded = torch.nn.functional.pad(audio, (size // 2, size))
    return 10 * padded.unfold(0, size, synth.hop)[: len(audio) // synth.hop + 1].square().mean(1).clamp_min(1e-10).log10()


def _pad(audio: Tensor, synth: SynthConfig, least: float) -> Tensor:
    """Silence at the end up to a multiple of half a second, so that notes form batches."""
    step = synth.control_rate // 2 * synth.hop
    blocks = max(-(-len(audio) // step), round(least * synth.sample_rate / step))
    return torch.nn.functional.pad(audio, (0, blocks * step - len(audio)))


def _entry(audio: Tensor, result, **about) -> dict:
    envelope, harmonics, noise = to_target(result.amplitudes, result.noise)
    return {**about, "wobble": result.wobble_cents, "audio": audio.cpu(), "f0": result.track.cpu(),
            "envelope": envelope.cpu(), "harmonics": harmonics.cpu(), "noise": noise.cpu(),
            "reliable": result.reliable.cpu()}


def even_out(notes: list[dict]) -> None:
    """Divide every note by (velocity / 127) ** DYNAMICS_CURVE, then all of them by one number.

    Soft notes are 20 dB and more below loud ones; training would ignore their details. The gain
    depends on velocity alone, so `Performer(dynamics=DYNAMICS_CURVE)` undoes it exactly and the
    differences between notes of one velocity survive.
    """
    gains = [(note["velocity"] / 127) ** -DYNAMICS_CURVE for note in notes]
    whole = 0.9 / max(g * float(n["audio"].abs().max()) for g, n in zip(gains, notes))
    for gain, note in zip(gains, notes):
        for key in ("audio", "harmonics", "noise"):
            note[key] = note[key] * (gain * whole)


def _save(notes: list[dict], out: Path, provenance: Provenance) -> None:
    if not notes:
        raise FileNotFoundError(f"no usable notes for {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    torch.save({"notes": notes, "synth": asdict(WIDEBAND), "provenance": asdict(provenance)}, temporary)
    temporary.replace(out)


def one_per_pitch(rows: list[dict]) -> list[dict]:
    """One take per pitch and dynamic marking: the highest string (the usual fingering), then the first take.

    Otherwise the network averages the timbres of up to three strings under identical inputs.
    """
    chosen: dict[tuple[str, str], dict] = {}
    for row in sorted(rows, key=lambda r: (r["String ID (if applicable)"], int(r["Instance ID"]), r["Path"])):
        chosen.setdefault((row["Pitch ID"], row["Dynamics"]), row)
    return list(chosen.values())


def prepare_tinysol(root: Path, instrument: str, out: Path, device: str, longest: float = 9.0,
                    moving: bool = False) -> list[str]:
    """`instrument` is the full name in the metadata. Every eighth note goes to validation.

    `moving` follows the pitch frame by frame, for bowed strings, whose players add some vibrato.
    """
    analyser = MovingAnalyser(WIDEBAND)
    synth, notes, rejected = WIDEBAND, [], []
    with open(root / "TinySOL_metadata.csv", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["Instrument (in full)"] == instrument]
    rows = one_per_pitch(rows)
    for index, row in enumerate(sorted(rows, key=lambda r: r["Path"])):
        path = next(p for p in (root / row["Path"], root / "TinySOL" / row["Path"]) if p.exists())
        audio, rate = read_wav(path)
        if rate != synth.sample_rate:
            raise ValueError(f"{path.name}: {rate} Hz")
        level = _level(audio, synth)
        sounding = (level > level.max() - 45).nonzero()[:, 0]
        start = max(0, int(sounding[0]) - 2)
        steady = level[sounding].median()
        off = int((level > steady - 8).nonzero()[-1]) - start
        audio = audio[start * synth.hop :]
        if len(audio) > longest * rate:  # no release in what remains
            audio = audio[: round(longest * 2) * (synth.control_rate // 2) * synth.hop]
        audio = _pad(audio, synth, 1.0)
        pitch, nominal = int(row["Pitch ID"]), float(midi_to_hz(torch.tensor(float(row["Pitch ID"]))))
        if moving:
            track, periodic = track_pitch(audio.to(device), synth, nominal / 1.19, nominal * 1.19)
            sure = periodic > 0.8
            centre = track[sure].median() if sure.any() else torch.tensor(nominal, device=device)
            near = (track / centre).log2().abs() < 0.05  # 60 cents
            result = analyser(audio.to(device), torch.where(sure & near, track, centre))
            cents = float(1200 * torch.log2(centre / nominal))
        else:
            result = analyse_note(audio.to(device), nominal, synth)
            cents = float(1200 * torch.log2(torch.tensor(result.f0 / nominal)))
        if abs(cents) > MAX_DETUNE_CENTS:
            rejected.append(f"{path.name}: {cents:+.0f} cents from its label")
            continue
        notes.append(_entry(audio, result, file=path.name, pitch=pitch, velocity=DYNAMICS[row["Dynamics"]],
                            duration=off / synth.control_rate, cents=cents, split="val" if index % 8 == 3 else "train"))
    even_out(notes)
    _save(notes, out, Provenance(f"tinysol/{instrument}", "TinySOL 6.0, Ircam / Cella et al.", "CC BY 4.0", True))
    return rejected


def sung_notes(audio: Tensor, synth: SynthConfig, low: float, high: float) -> list[tuple[int, int, bool, bool, float]]:
    """(first frame, last frame, true onset, true ending, MIDI pitch) of every steady note of a phrase."""
    track, periodic = track_pitch(audio, synth, low, high)
    level = _level(audio, synth)
    voiced = (periodic > 0.8) & (level > level.max() - 35)
    midi = 69 + 12 * torch.log2(track / 440)
    width = round(0.19 * synth.control_rate) | 1  # one vibrato cycle
    wide = torch.nn.functional.pad(midi[None, None], (width // 2, width // 2), mode="replicate")[0, 0]
    centre = wide.unfold(0, width, 1).median(1).values.tolist()
    voiced = voiced.tolist()
    found, start = [], None
    for i in range(len(voiced) + 1):
        go_on = (i < len(voiced) and voiced[i] and start is not None
                 and abs(centre[i] - centre[min(start + width, i)]) < 0.6)
        if start is not None and not go_on:
            if i - start >= 0.5 * synth.control_rate:
                found.append((start, i - 1))
            start = None
        if start is None and i < len(voiced) and voiced[i]:
            start = i
    near = round(0.08 * synth.control_rate)
    notes = []
    for first, last in found:
        onset = first < near or not any(voiced[max(0, first - near) : max(0, first - 2)])
        ending = not any(voiced[last + 3 : last + near])
        middle = midi[first : last + 1].median()
        notes.append((first, last, onset, ending, float(middle)))
    return notes


def lonely(pitches: list[float], reach: float = 2.5) -> list[bool]:
    """Marks pitches without another one within `reach` semitones: octave slips and other accidents."""
    return [sum(abs(p - q) < reach for q in pitches) < 2 for p in pitches]


def prepare_vocalset(root: Path, singer: str, out: Path, device: str, low: float = 60, high: float = 1200) -> list[str]:
    """All steadily sung vowels of one singer. Velocity is measured loudness: 5% to 95% become 25 to 120."""
    synth, analyser, notes, rejected = WIDEBAND, MovingAnalyser(WIDEBAND), [], []
    wanted = {("long_tones", t) for t in ("straight", "forte", "pp")}
    wanted |= {(c, t) for c in ("scales", "arpeggios") for t in ("straight", "slow_forte", "slow_piano")}
    for path in sorted(root.glob(f"FULL/{singer}/*/*/*.wav")):
        vowel = path.stem.rsplit("_", 1)[-1].lower()
        if (path.parts[-3], path.parts[-2]) not in wanted or path.name.startswith("."):
            continue
        if vowel not in VOWELS:
            rejected.append(f"{path.name}: no vowel in the name")
            continue
        audio, rate = read_wav(path)
        if rate != synth.sample_rate:
            raise ValueError(f"{path.name}: {rate} Hz")
        for first, last, onset, ending, pitch in sung_notes(audio.to(device), synth, low, high):
            quarter = synth.control_rate // 4
            if onset:
                first = max(0, first - 5)  # 20 ms of breath before the tone
            else:
                first += round(0.06 * synth.control_rate)  # past the glide from the note before
            last = last + round(0.35 * synth.control_rate) if ending else last - round(0.04 * synth.control_rate)
            if not ending:  # a multiple of a quarter second, with nothing invented at the end
                last = first + (last - first) // quarter * quarter
            piece = audio[first * synth.hop : last * synth.hop]
            if len(piece) < 0.5 * rate - synth.hop:
                continue
            piece = _pad(piece, synth, 0.5) if ending else piece
            track = track_pitch(piece.to(device), synth, low, high)[0]
            centre = float(midi_to_hz(torch.tensor(pitch)))
            track = torch.where((track / centre).log2().abs() < 0.15, track, centre)  # octave slips, silence
            result = analyser(piece.to(device), track)
            if float(result.amplitudes.max()) < 1e-3:
                rejected.append(f"{path.name}: too quiet at {first / synth.control_rate:.1f} s")
                continue
            gate = (last - first) / synth.control_rate - 0.35 if ending else NEVER
            shift = 0 if onset else round(INSIDE * synth.control_rate)
            notes.append(_entry(piece, result, file=path.name, pitch=pitch, velocity=0.0, duration=gate,
                                cents=0.0, split="val" if len(notes) % 12 == 5 else "train", offset=shift,
                                extra=[float(vowel == v) for v in VOWELS]))
    alone = lonely([n["pitch"] for n in notes])
    rejected += [f"{n['file']}: lone pitch {n['pitch']:.1f}" for n, out_of_place in zip(notes, alone) if out_of_place]
    notes = [n for n, out_of_place in zip(notes, alone) if not out_of_place]
    loud = torch.tensor([float(20 * n["audio"].square().mean().sqrt().clamp_min(1e-6).log10()) for n in notes])
    bottom, top = loud.quantile(0.05), loud.quantile(0.95)
    for note, value in zip(notes, loud):
        note["velocity"] = float((25 + 95 * (value - bottom) / (top - bottom)).clamp(15, 127))
    even_out(notes)
    _save(notes, out, Provenance(f"vocalset/{singer}", "VocalSet 1.0, Wilkins et al.", "CC BY 4.0", True))
    return rejected
