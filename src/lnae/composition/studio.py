"""Check and play scores with the instruments listed in instruments.yaml."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import yaml
from torch import Tensor

from lnae.audio.wav import write_wav
from lnae.composition.score import FORMAT, KIT, Part, Score, ScoreError, parse_score, pitch_name, review, score_notes
from lnae.dsp import DRUMS, Channel, master, mix_down
from lnae.dsp.mixing import resample
from lnae.performance.midi import MidiNote
from lnae.performance.performer import DrumKit, Performer, Style
from lnae.training.trainer import load_instrument

DEFAULT_REVERB = {KIT: 0.12}  # other instruments: `reverb` in instruments.yaml, else 0.2
SAMPLE_RATE = 44100  # of songs and drums; instruments may run at a lower rate and lack the top


class Studio:
    def __init__(self, root: Path, songs: Path | None = None, device: str | None = None) -> None:
        self.root, self.songs = root, songs or root / "runs" / "songs"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.listed: dict[str, dict] = yaml.safe_load((root / "instruments.yaml").read_text(encoding="utf-8"))
        self._loaded: dict[str, list[Performer]] = {}

    def instrument(self, name: str) -> list[Performer]:
        """The performers of an instrument: one, or several people when `checkpoint` is a list, as in a choir."""
        if name not in self._loaded:
            entry = self.listed[name]
            paths = entry["checkpoint"]
            self._loaded[name] = [
                Performer(load_instrument(self.root / path, self.device)[0], dynamics=entry.get("dynamics", 0.0),
                          decays=entry.get("decays", False), extra=tuple(entry.get("extra", ())),
                          held=entry.get("held", 3.0))
                for path in ([paths] if isinstance(paths, str) else paths)]
        return self._loaded[name]

    def _range(self, name: str) -> tuple[float, float]:
        """The pitches that every performer of the instrument has learned."""
        ranges = [p.model.config.pitch_range for p in self.instrument(name)]
        return max(low for low, _ in ranges), min(high for _, high in ranges)

    def _play(self, name: str, notes: list[MidiNote], players: int, seed: int, style: Style) -> Tensor:
        """[T] for one player, else [2, T]. Several people share the players, and all are heard."""
        people = self.instrument(name)
        if len(people) == 1 and players == 1:
            return people[0].perform(notes, seed, style)
        each = [max(1, (players + i) // len(people)) for i in range(len(people))]
        balance = self.listed[name].get("balance", [1.0] * len(people))  # one gain per person
        takes = [p.ensemble(notes, n, seed + 50_000 * i, style) * gain * (n / sum(each)) ** 0.5
                 for i, (p, n, gain) in enumerate(zip(people, each, balance, strict=True))]
        audio = takes[0].new_zeros(2, max(t.shape[1] for t in takes))
        for take in takes:
            audio[:, : take.shape[1]] += take
        return audio

    @staticmethod
    def _style(part: Part, entry: dict, humanize: float) -> Style:
        """The part's own settings, else the instrument's. `humanize` 0.5 is the normal amount of drift."""
        return Style(
            legato=entry.get("legato", False) if part.legato is None else part.legato,
            vibrato=entry.get("vibrato", 0.0) if part.vibrato is None else part.vibrato,
            drift_cents=2 * humanize * entry.get("drift_cents", 0.0),
            drift_db=2 * humanize * entry.get("drift_db", 0.0), vary=2 * humanize)

    def guide(self) -> str:
        """The score format and the available instruments."""
        lines = [FORMAT, "Instruments:"]
        for name, entry in self.listed.items():
            low, high = self._range(name)
            lines.append(f"  {name}: {pitch_name(int(low))} to {pitch_name(int(high))}. {entry['about']}")
        lines.append(f"  {KIT}: {', '.join(DRUMS)}. Synthesised kit; every hit rings out by itself.")
        lines.append("There are no other instruments yet. The song is stereo at 44.1 kHz. Instruments marked NSynth have nothing above 8 kHz.")
        return "\n".join(lines)

    def _review(self, text: str) -> tuple[Score, str]:
        score = parse_score(text)
        unknown = {p.instrument for p in score.parts.values()} - {*self.listed, KIT}
        if unknown:
            raise ScoreError(f"unknown instruments {sorted(unknown)}; available: {sorted([*self.listed, KIT])}")
        ranges = {p.instrument: self._range(p.instrument)
                  for p in score.parts.values() if p.instrument != KIT}
        warnings, facts = review(score, ranges)
        lines = [f"- {fact}" for fact in facts]
        lines += ["Warnings (check each; some may be intended):", *(f"- {w}" for w in warnings)] if warnings else []
        return score, "\n".join(lines)

    def check(self, text: str) -> str:
        return "The score can be played.\n" + self._review(text)[1]

    def render(self, text: str) -> str:
        """Play the score. Every render gets a new version number; nothing is overwritten."""
        score, summary = self._review(text)
        rate = SAMPLE_RATE
        channels = []
        strums = {name: entry.get("strum", 0.0) for name, entry in self.listed.items()}
        for seed, (name, notes) in enumerate(score_notes(score, strums=strums).items()):
            part = score.parts[name]
            entry = self.listed.get(part.instrument, {})
            if part.instrument == KIT:
                audio = DrumKit(rate).perform(notes, first_seed=seed * 100_000)
            else:
                audio = self._play(part.instrument, notes, part.players or entry.get("players", 1), seed * 100_000,
                                   self._style(part, entry, score.humanize))
                audio = resample(audio, self.instrument(part.instrument)[0].synth.sample_rate, rate)
            audio = audio * part.volume * entry.get("level", 1.0)
            reverb = part.reverb
            if reverb is None:
                reverb = entry.get("reverb", DEFAULT_REVERB.get(part.instrument, 0.2))
            channels.append(Channel(audio, part.pan, reverb, entry.get("low_cut", 0.0)))
        mix = mix_down(channels, rate, score.room, length=round(score.seconds * rate))
        audio, _, cut = master(mix, rate)
        # Hangul and other letters are kept; anything that could form a path is not.
        slug = re.sub(r"[^\w-]+", "_", score.title).strip("_")[:60] or "song"
        self.songs.mkdir(parents=True, exist_ok=True)
        version = 1
        while (self.songs / f"{slug}-v{version}.yaml").exists():
            version += 1
        base = self.songs / f"{slug}-v{version}"
        base.with_name(base.name + ".yaml").write_text(text, encoding="utf-8")
        wav = base.with_name(base.name + ".wav")
        write_wav(wav, audio, rate)
        lines = [f"Wrote {wav}", summary, "Loudness by section (RMS, dB below full scale):"]
        beat = 0.0
        for name, bars in score.sections:
            beats = float(bars * score.beats_per_bar)
            start, end = (round(score.time(b) * rate) for b in (beat, beat + beats))
            level = 20 * audio[:, start:end].square().mean().sqrt().clamp_min(1e-6).log10()
            lines.append(f"- {name}: {float(level):.1f}")
            beat += beats
        if cut > 6:
            lines.append(f"The limiter cut the highest peak by {cut:.0f} dB; one part or hit is much louder "
                         "than the rest.")
        return "\n".join(lines)
