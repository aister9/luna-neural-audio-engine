"""Check and play scores with the instruments listed in instruments.yaml, and in research/ if the score asks for it."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

from lnae.audio.export import find_ffmpeg
from lnae.audio.wav import write_wav
from lnae.composition import game
from lnae.composition.balance import buried, section_powers
from lnae.composition.score import AUTOMATIC, DANCE_KIT, FORMAT, KICKS, KIT, KITS, TIMPANI, TIMPANI_RANGE, Part, Score, ScoreError, parse_score, pitch_name, review, score_notes
from lnae.dsp import DRUMS, Channel, Mixer, master
from lnae.datasets.provenance import Provenance
from lnae.dsp.effects import Curve, Effects, apply_effects, compressor_gain, ducking, gate
from lnae.dsp.measured import source as measured_source
from lnae.dsp.mixing import limit, lufs, master_gain, resample
from lnae.performance.midi import MidiNote
from lnae.dsp.synths import PATCHES
from lnae.models.vocal_tract import PROVENANCE as THROATS
from lnae.models.vocal_tract import VocalTract, throats
from lnae.performance.performer import DrumKit, Performer, Singer, Style, StruckPlayer, SynthPlayer, Timpani
from lnae.training.trainer import load_instrument

DEFAULT_REVERB = {KIT: 0.12, DANCE_KIT: 0.04, TIMPANI: 0.35}  # other instruments: `reverb` in instruments.yaml, else 0.2
SAMPLE_RATE = 44100  # of songs and drums; instruments may run at a lower rate and lack the top


class Studio:
    def __init__(self, root: Path, songs: Path | None = None, device: str | None = None) -> None:
        self.root, self.songs = root, songs or root / "runs" / "songs"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.listed: dict[str, dict] = yaml.safe_load((root / "instruments.yaml").read_text(encoding="utf-8"))
        extra = root / "research" / "instruments.yaml"  # may be deleted; nothing else depends on it
        research = yaml.safe_load(extra.read_text(encoding="utf-8")) if extra.is_file() else {}
        self.entries: dict[str, dict] = {**research, **self.listed}
        self._loaded: dict[str, list[Performer | StruckPlayer]] = {}

    def instrument(self, name: str) -> list[Performer | StruckPlayer]:
        """The performers of an instrument: one, or several people when `checkpoint` is a list, as in a choir."""
        if name not in self._loaded:
            entry = self.entries[name]
            if "voice" in entry:
                self._loaded[name] = self._choir(entry)
                return self._loaded[name]
            paths = entry["checkpoint"]
            if entry.get("struck"):
                self._loaded[name] = [StruckPlayer(self.root / paths, SAMPLE_RATE, entry.get("damping", 0.0), entry.get("undamped", 128))]
                return self._loaded[name]
            self._loaded[name] = [
                self._performer(self.root / path, dynamics=entry.get("dynamics", 0.0),
                          decays=entry.get("decays", False), extra=tuple(entry.get("extra", ())),
                          held=entry.get("held", 3.0))
                for path in ([paths] if isinstance(paths, str) else paths)]
        return self._loaded[name]

    def _choir(self, entry: dict) -> list[Performer]:
        """Twelve singers computed from the shapes of their throats; neighbours in the list stand apart."""
        singers = []
        count = len(throats()[entry["voice"]])
        for i in range(count):
            model = VocalTract(entry["voice"], entry.get("women", False), i).to(self.device)
            singer = Singer(model, 2 * (5 * i % count) / (count - 1) - 1, held=entry.get("held", 3.0), dynamics=entry.get("dynamics", 0.0))
            singer.provenance = THROATS
            singers.append(singer)
        return singers

    def _performer(self, path: Path, **settings: Any) -> Performer:
        model, checkpoint = load_instrument(path, self.device)
        performer = Performer(model, **settings)
        performer.provenance = Provenance(**checkpoint["provenance"]) if checkpoint.get("provenance") else None
        return performer

    def _range(self, name: str) -> tuple[float, float]:
        """The pitches that every performer of the instrument has learned."""
        if synth := self.entries[name].get("synth"):
            return PATCHES[synth].low, PATCHES[synth].high
        if self.entries[name].get("struck"):
            model = self.instrument(name)[0].model
            return model.low, model.high
        ranges = [p.model.config.pitch_range for p in self.instrument(name)]
        return max(low for low, _ in ranges), min(high for _, high in ranges)

    def _play(self, name: str, notes: list[MidiNote], players: int, seed: int, style: Style) -> Tensor:
        """[T] for one player, else [2, T]. Several people share the players, and all are heard."""
        people = self.instrument(name)
        if len(people) == 1 and players == 1:
            return people[0].perform(notes, seed, style)
        if isinstance(people[0], Singer):
            people = people[:players]  # everyone is another person, so there are no more than these
        each = [max(1, (players + i) // len(people)) for i in range(len(people))]
        balance = self.entries[name].get("balance", [1.0] * len(people))  # one gain per person
        audio = torch.zeros(2, 0)
        for i, (person, n, gain) in enumerate(zip(people, each, balance, strict=True)):
            take = person.ensemble(notes, n, seed + 50_000 * i, style).mul_(gain * (n / sum(each)) ** 0.5)
            person.forget()  # so that a choir does not hold the notes of all its singers
            if take.shape[1] > audio.shape[1]:
                audio, take = take, audio
            audio[:, : take.shape[1]] += take
        return audio

    @staticmethod
    def _style(part: Part, entry: dict, humanize: float) -> Style:
        """The part's own settings, else the instrument's. `humanize` 0.5 is the normal amount of drift."""
        return Style(
            legato=entry.get("legato", False) if part.legato is None else part.legato,
            vibrato=entry.get("vibrato", 0.0) if part.vibrato is None else part.vibrato,
            drift_cents=2 * humanize * entry.get("drift_cents", 0.0),
            drift_db=2 * humanize * entry.get("drift_db", 0.0), vary=2 * humanize,
            swell=entry.get("swell", 0.0), bow=entry.get("bow", 0.0), glide=entry.get("glide", 0.05),
            quick=entry.get("quick", 0.0) if part.quick is None else part.quick,
            breath=entry.get("breath", 0.0), body=entry.get("body", 0.0),
            **{key: 2 * humanize * entry.get(key, 0.0) for key in ("jitter", "alive", "scoop", "stroke", "motion")})

    def guide(self) -> str:
        """The score format and the available instruments."""
        lines = [FORMAT, "Instruments:"]
        for name, entry in self.listed.items():
            low, high = self._range(name)
            lines.append(f"  {name}: {pitch_name(int(low))} to {pitch_name(int(high))}. {entry['about']}")
        lines.append(f"  {KIT}: {', '.join(DRUMS)}. Synthesised kit; every hit rings out by itself. bassdrum and the taikos are large orchestral drums, clang is a struck iron plate for rare, menacing accents; kick and toms suit bands. bassdrum, crash, gong, anvil and orchsnare are modelled on an orchestra.")
        lines.append(f"  {DANCE_KIT}: the same names, but tight, dry and bright, for electronic music and pop. hardkick is long and "
                     "distorted (artcore, hardcore); impact is a boom with a cloud for the first beat of a drop.")
        lines.append(f"  {TIMPANI}: {pitch_name(TIMPANI_RANGE[0])} to {pitch_name(TIMPANI_RANGE[1])}. Kettledrums; every stroke rings. "
                     "`tremolo: 14` makes rolls. Root and fifth of the harmony, strong beats, climbs.")
        lines.append("There are no other instruments yet. The song is stereo at 44.1 kHz.")
        return "\n".join(lines)

    @staticmethod
    def styles() -> str:
        """How to write common kinds of game music."""
        return (Path(__file__).parent / "styles.md").read_text(encoding="utf-8")

    def _has_weights(self, name: str) -> bool:
        paths = self.entries.get(name, {}).get("checkpoint", [])  # drums and timpani need none
        return all((self.root / path).is_file() for path in ([paths] if isinstance(paths, str) else paths))

    def _review(self, text: str) -> tuple[Score, str]:
        score = parse_score(text)
        allowed = self.entries if score.purpose == "research" else self.listed
        unknown = {p.instrument for p in score.parts.values()} - {*allowed, *KITS, TIMPANI}
        if locked := sorted(unknown & set(self.entries)):
            raise ScoreError(f"{locked} are for research only, not for music that is sold; to use them anyway "
                             f"write `purpose: research`. Other instruments: {', '.join([*self.listed, *KITS, TIMPANI])}")
        if unknown:
            raise ScoreError(f"unknown instruments {sorted(unknown)}; available: {sorted([*allowed, *KITS, TIMPANI])}")
        missing = [name for name in dict.fromkeys(p.instrument for p in score.parts.values()) if not self._has_weights(name)]
        if missing:
            raise ScoreError(f"no weights for {missing}. LNAE does not distribute the research instruments; "
                             "research/weights/README.md says how to train them")
        if score.purpose == "commercial" and not self.credits(score)[1]:
            free = [n for n in self.listed if "synth" in self.listed[n] or all(p.provenance and p.provenance.commercial_use
                                                  for p in self.instrument(n))]
            raise ScoreError(f"purpose is commercial, but {self.credits(score)[0].splitlines()[-2]}. "
                             f"Cleared instruments: {', '.join([*free, *KITS, TIMPANI])}")
        ranges = {p.instrument: TIMPANI_RANGE if p.instrument == TIMPANI else self._range(p.instrument)
                  for p in score.parts.values() if p.instrument not in KITS}
        warnings, facts = review(score, ranges)
        lines = [f"- {fact}" for fact in facts]
        lines += ["Warnings (check each; some may be intended):", *(f"- {w}" for w in warnings)] if warnings else []
        return score, "\n".join(lines)

    def check(self, text: str) -> str:
        return "The score can be played.\n" + self._review(text)[1]

    def _channels(self, score: Score, span: tuple[Fraction, Fraction] | None = None,
                  origin: float = 0.0) -> Iterator[tuple[str, Channel]]:
        """The parts one after another, played, so that only one is in memory. With `span` only those beats; `origin` is the second of the song at sample 0."""
        strums = {name: entry.get("strum", 0.0) for name, entry in self.entries.items()}
        everyone = score_notes(score, strums=strums, span=span)
        for seed, (name, notes) in enumerate(everyone.items()):
            if not notes:
                continue
            notes = [replace(n, start=max(0.0, n.start - origin)) for n in notes]
            part = score.parts[name]
            entry = self.entries.get(part.instrument, {})
            if part.instrument in KITS:
                audio = DrumKit(SAMPLE_RATE, part.instrument == DANCE_KIT).perform(notes, first_seed=seed * 100_000)
            elif part.instrument == TIMPANI:
                audio = Timpani(SAMPLE_RATE).perform(notes, first_seed=seed * 100_000)
            elif "synth" in entry:
                if PATCHES[entry["synth"]].wave in ("rise", "fall", "swell", "texture"):  # these fill their written length
                    notes = [replace(n, duration=n.duration / part.length) for n in notes]
                audio = SynthPlayer(entry["synth"], SAMPLE_RATE).perform(
                    notes, seed * 100_000, entry.get("legato", False) if part.legato is None else part.legato,
                    entry.get("vibrato", 0.0) if part.vibrato is None else part.vibrato, entry.get("glide", 0.05))
            elif entry.get("struck"):
                audio = self.instrument(part.instrument)[0].perform(notes, seed * 100_000, part.mute)
            else:
                if entry.get("rings"):  # short strokes sound to their natural end, whatever the written length
                    notes = [replace(n, duration=entry["rings"]) for n in notes]
                audio = self._play(part.instrument, notes, part.players or entry.get("players", 1), seed * 100_000,
                                   self._style(part, entry, score.humanize))
                for performer in self.instrument(part.instrument):
                    performer.forget()
                audio = resample(audio, self.instrument(part.instrument)[0].synth.sample_rate, SAMPLE_RATE)
            reverb = part.reverb
            if reverb is None:
                reverb = entry.get("reverb", DEFAULT_REVERB.get(part.instrument, 0.2))
            audio *= part.volume * entry.get("level", 1.0)
            kicks = [n.start - origin for n in everyone.get(part.duck, []) if n.pitch in KICKS]
            audio = apply_effects(audio, self._effects(score, name, kicks, origin), SAMPLE_RATE)
            yield name, Channel(audio, part.pan, reverb, entry.get("low_cut", 0.0) if part.low_cut is None else part.low_cut)

    def _effects(self, score: Score, name: str, kicks: list[float], origin: float) -> Effects:
        """The effects of a part, with everything that is written in beats turned into seconds."""
        part = score.parts[name]
        entry = self.entries.get(part.instrument, {})
        effects = Effects(max(part.drive, entry.get("drive", 0.0)), part.amp or entry.get("amp", False), part.eq, 0.0, part.high_cut, part.comp, part.chorus, width=part.width)
        starts = sorted(n.beat for n in score.notes if n.part == name)
        off = {"volume": 1.0, "cutoff": math.log2(40000), "lowcut": math.log2(5)}
        for what in AUTOMATIC:
            curve: Curve = []
            ended = None  # beat at which the last written move stopped; its value stays until the part plays again
            for points in [points for kind, points in score.auto.get(name, []) if kind == what]:
                begin = points[0][0]
                back = next((b for b in starts if ended is not None and ended <= b < begin), None)
                if back is not None:
                    curve += [(score.time(back) - origin - 0.004, curve[-1][1]), (score.time(back) - origin, off[what])]
                if not curve or back is not None:
                    curve.append((score.time(begin) - origin - 0.004, off[what]))
                for i, (beat, value) in enumerate(points):  # a last value belongs to the end of the section, not to the next one
                    late = 0.005 if i == len(points) - 1 else 0.0
                    curve.append((score.time(beat) - origin - late, value if what == "volume" else math.log2(value)))
                ended = points[-1][0]
            back = next((b for b in starts if ended is not None and b >= ended), None)
            if back is not None:
                curve += [(score.time(back) - origin - 0.004, curve[-1][1]), (score.time(back) - origin, off[what])]
            if curve and what == "volume":
                effects.volume.append(curve)
            elif curve:
                effects.filter.append(("low" if what == "cutoff" else "high", curve))
        if part.gate:
            effects.volume.append(gate(part.gate, [score.time(score.swung(Fraction(i, 4))) - origin for i in range(int(score.beats * 4) + 1)]))
        if part.delay:
            beats, level, again = part.delay
            effects.delay = beats * 60 / score.tempo, level, again
        if kicks:
            effects.duck.append(ducking(kicks, part.duck_db, part.duck_time))
        return effects

    def _layers(self, score: Score, span: tuple[Fraction, Fraction] | None, origin: float) -> dict[str, Tensor]:
        """[2, T] for each layer of the score, reverb included. The room adds up, so the layers do too."""
        mixers = {part.layer: Mixer(SAMPLE_RATE, score.room) for part in score.parts.values()}
        for name, channel in self._channels(score, span, origin):
            mixers[score.parts[name].layer].add(channel)
        layers = {layer: mixers.pop(layer).result() for layer in list(mixers)}
        size = max(a.shape[1] for a in layers.values())
        return {n: torch.nn.functional.pad(a, (0, size - a.shape[1])) for n, a in layers.items()}

    def _new(self, title: str, text: str) -> Path:
        """Save the score under the next free version number. Returns the path without its suffix."""
        # Hangul and other letters are kept; anything that could form a path is not.
        slug = re.sub(r"[^\w-]+", "_", title).strip("_")[:60] or "song"
        self.songs.mkdir(parents=True, exist_ok=True)
        version = 1
        while (self.songs / f"{slug}-v{version}.yaml").exists():
            version += 1
        base = self.songs / f"{slug}-v{version}"
        base.with_name(base.name + ".yaml").write_text(text, encoding="utf-8")
        return base

    def credits(self, score: Score) -> tuple[str, bool]:
        """The attribution that the recordings behind this score require, and whether all allow selling."""
        sources: dict[tuple[str, str], list[str]] = {}
        blocked = []
        for name in dict.fromkeys(p.instrument for p in score.parts.values()):
            if "synth" in self.entries.get(name, {}):  # computed, so nobody has to be named
                continue
            if name in (*KITS, TIMPANI):
                sources[measured_source(), "CC0"] = ["drums"]
                continue
            for performer in self.instrument(name):
                origin = performer.provenance
                if origin is None or not origin.commercial_use:
                    blocked.append(name)
                if origin is not None:
                    sources.setdefault((origin.source, origin.license), []).append(origin.dataset)
        lines = ["Instruments of this music were modelled with LNAE from this data:"]
        lines += [f"- {source}, {license}: {', '.join(dict.fromkeys(sets))}"
                  for (source, license), sets in sources.items()]
        if blocked:
            lines.append(f"NOT cleared for commercial use because of: {', '.join(dict.fromkeys(blocked))}")
        lines.append("This is a working record, not legal advice.")
        return "\n".join(lines) + "\n", not blocked

    def render(self, text: str) -> str:
        """Play the score. Every render gets a new version number; nothing is overwritten."""
        score, summary = self._review(text)
        rate = SAMPLE_RATE
        beat, places = 0.0, []
        for name, bars in score.sections:
            beats = float(bars * score.beats_per_bar)
            places.append((name, *(round(score.time(b) * rate) for b in (beat, beat + beats))))
            beat += beats
        mixer = Mixer(rate, score.room, round(score.seconds * rate))
        powers = {}
        for name, channel in self._channels(score):
            starts = [score.time(n.beat) * rate for n in score.notes if n.part == name]
            heard = section_powers(channel.audio, places, rate)
            # A section with only the tail of a part, such as its echoes, says nothing about the balance.
            plays = {place for place, begin, end in places if any(begin - 1 <= s < end - 1 for s in starts)}
            powers[name] = {place: power if place in plays else torch.zeros_like(power) for place, power in heard.items()}
            mixer.add(channel)
        audio = mixer.result()
        if score.glue:
            audio *= compressor_gain(audio, 0.5 * score.glue, rate)
        audio, _, cut = master(audio, rate, score.loudness, overwrite=True)
        base = self._new(score.title, text)
        wav = base.with_name(base.name + ".wav")
        write_wav(wav, audio, rate)
        lines = [f"Wrote {wav}", summary, "Loudness by section (RMS, dB below full scale):"]
        for name, start, end in places:
            level = 20 * audio[:, start:end].square().mean().sqrt().clamp_min(1e-6).log10()
            lines.append(f"- {name}: {float(level):.1f}")
        covered = buried(powers, {n: p.volume for n, p in score.parts.items()})
        if covered:
            lines += ["Balance (measured, not heard; background parts may stay buried):", *(f"- {c}" for c in covered)]
        if cut > 6 + max(0, score.loudness + 14):
            lines.append(f"The limiter cut the highest peak by {cut:.0f} dB; one part or hit is much louder "
                         "than the rest.")
        return "\n".join(lines)

    def export(self, text: str, loudness: float = -16.0) -> str:
        """Write the files a game needs into a new folder: the music, its layers, cues and credits."""
        score, summary = self._review(text)
        rate = SAMPLE_RATE
        loop, ending = None, None
        if score.loop:
            begin, end = (score.time(b) for b in score.loop)
            intro = self._layers(score, (Fraction(0), score.loop[0]), 0.0) if score.loop[0] else {}
            lead = round(min(game.LEAD, begin) * rate)
            at, length = round(begin * rate), round((end - begin) * rate)
            looped = game.join(intro, self._layers(score, score.loop, (at - lead) / rate), at, length, lead)
            layers, loop = looped.layers, (looped.start, looped.end)
            if score.loop[1] < score.beats:
                ending = self._layers(score, (score.loop[1], score.beats), end)
        else:
            layers = self._layers(score, None, 0.0)
        quiet = [name for name, audio in layers.items() if not audio.any()]
        layers = {name: audio for name, audio in layers.items() if name not in quiet}
        whole = sum(layers.values())
        glue = compressor_gain(whole, 0.5 * score.glue, rate) if score.glue else 1.0
        gain = glue * master_gain(whole * glue, rate, loudness)
        del whole
        done = {name: audio * gain for name, audio in layers.items()}
        if loop:
            done = {name: game.seal(audio, *loop, rate) for name, audio in done.items()}
        full = sum(done.values())
        base = self._new(score.title, text)
        folder = base.with_name(base.name + "_game")
        sounds = {"music": full, **(done if len(done) > 1 else {})}
        files = {name: game.write_files(folder, name, audio, rate, loop) for name, audio in sounds.items()}
        if ending:
            tail = sum(ending.values()) * float(gain.max())  # the gain where the limiter rests
            files["ending"] = game.write_files(folder, "ending", limit(tail, rate)[0], rate, None)
        credits, commercial = self.credits(score)
        (folder / "CREDITS.txt").write_text(credits, encoding="utf-8")
        game.write_cues(folder, score, rate, loop, list(done), full, files, commercial)
        lines = [f"Wrote {folder}", summary, f"Layers: {', '.join(done)}",
                 f"Loudness {lufs(full, rate):.1f} LUFS, peak {float(full.abs().max()):.2f}"]
        if loop:
            lines.append(f"Loop from {loop[0] / rate:.2f} s to {loop[1] / rate:.2f} s (samples {loop[0]} to {loop[1]})")
        if quiet:
            lines.append(f"Layers without a note were left out: {', '.join(quiet)}")
        if not find_ffmpeg():
            lines.append("No Ogg files: set LNAE_FFMPEG to the path of ffmpeg to get them.")
        return "\n".join([*lines, credits])
