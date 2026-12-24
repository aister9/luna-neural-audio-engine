"""Check and play scores with the instruments listed in instruments.yaml."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import yaml

from lnae.audio.wav import write_wav
from lnae.composition.score import FORMAT, KIT, Score, ScoreError, parse_score, pitch_name, review, score_notes
from lnae.dsp import DRUMS
from lnae.performance.performer import DrumKit, Performer, song_level
from lnae.training.trainer import load_instrument

SONG_GAIN = 0.5
SAMPLE_RATE = 16000  # of every instrument so far, and of the drum kit


class Studio:
    def __init__(self, root: Path, songs: Path | None = None, device: str | None = None) -> None:
        self.root, self.songs = root, songs or root / "runs" / "songs"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.listed: dict[str, dict] = yaml.safe_load((root / "instruments.yaml").read_text(encoding="utf-8"))
        self._loaded: dict[str, Performer] = {}

    def instrument(self, name: str) -> Performer:
        if name not in self._loaded:
            entry = self.listed[name]
            model, _ = load_instrument(self.root / entry["checkpoint"], self.device)
            if model.synth.sample_rate != SAMPLE_RATE:
                raise ScoreError(f"{name} does not run at {SAMPLE_RATE} Hz")
            self._loaded[name] = Performer(model, dynamics=entry.get("dynamics", 0.0),
                                             decays=entry.get("decays", False))
        return self._loaded[name]

    def guide(self) -> str:
        """The score format and the available instruments."""
        lines = [FORMAT, "Instruments:"]
        for name, entry in self.listed.items():
            low, high = self.instrument(name).model.config.pitch_range
            lines.append(f"  {name}: {pitch_name(int(low))} to {pitch_name(int(high))}. {entry['about']}")
        lines.append(f"  {KIT}: {', '.join(DRUMS)}. Synthesised kit; every hit rings out by itself.")
        lines.append("There are no other instruments yet. The sound is mono at 16 kHz.")
        return "\n".join(lines)

    def _review(self, text: str) -> tuple[Score, str]:
        score = parse_score(text)
        unknown = {p.instrument for p in score.parts.values()} - {*self.listed, KIT}
        if unknown:
            raise ScoreError(f"unknown instruments {sorted(unknown)}; available: {sorted([*self.listed, KIT])}")
        ranges = {p.instrument: self.instrument(p.instrument).model.config.pitch_range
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
        mix = torch.zeros(round(score.seconds * rate))  # keeps rests at the end
        for seed, (name, notes) in enumerate(score_notes(score).items()):
            part = score.parts[name]
            performer = DrumKit(rate) if part.instrument == KIT else self.instrument(part.instrument)
            audio = performer.perform(notes, first_seed=seed * 100_000) * part.volume
            length = max(len(mix), len(audio))
            mix, audio = (torch.nn.functional.pad(x, (0, length - len(x))) for x in (mix, audio))
            mix = mix + audio
        audio, gain = song_level(mix, SONG_GAIN)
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
            start, end = (round(b * 60 / score.tempo * rate) for b in (beat, beat + beats))
            level = 20 * audio[start:end].square().mean().sqrt().clamp_min(1e-6).log10()
            lines.append(f"- {name}: {float(level):.1f}")
            beat += beats
        if gain < SONG_GAIN:
            lines.append(f"The whole song was lowered by {SONG_GAIN / gain:.2f}x to avoid clipping.")
        return "\n".join(lines)
