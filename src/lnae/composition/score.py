"""The text score: parse it, check it, and turn it into notes."""

from __future__ import annotations

import bisect
import math
import random
import re
from dataclasses import dataclass, field, replace
from fractions import Fraction

import yaml

from lnae.composition.chords import parse_chord, voice
from lnae.dsp import DRUMS
from lnae.dsp.textures import TEXTURES
from lnae.performance.midi import MidiNote

MAX_BEATS = 4000
TIMPANI = "timpani"  # built in too, but with pitches
TIMPANI_RANGE = (40, 57)
KIT, DANCE_KIT = "drums", "dancedrums"  # the instrument names of the built-in drum kits
KITS = (KIT, DANCE_KIT)
KICKS = (DRUMS["kick"], DRUMS["hardkick"], DRUMS["bassdrum"])  # what `duck` listens to
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10, 11)}  # minor: with raised 7th
PITCH = re.compile(r"([A-G])([#b]?)(-?\d)")
TOKEN = re.compile(r"(\[[^\]]*\]|\([^)]*\)|[^\s:\[\]()]+):(\d+(?:\.\d+)?(?:/\d+)?)(?:@(\d+))?(~?)")

FORMAT = """\
A score is YAML:

title: Short name
tempo: 92              # quarter notes per minute
beats_per_bar: 3
key: D minor           # optional: "<note> major" or "<note> minor", used only for checking
humanize: 0.5          # optional, 0 to 1: small random timing and velocity differences
room: 1.4              # optional reverb time in seconds, 0.3 (small room) to 6 (cathedral)
sync: {0: 0, 16: 7.21} # optional, for film: beat of the song -> second. The tempo bends in between;
                       # beats may be fractions such as 17/3
loop: [B, C]           # optional, for games: from the first B to the last C of `form` repeats for ever;
                       # what comes before is a one-time intro, what comes after a separate ending
themes: {hero: "D4:1 F4:1 A4:1 | G4:3"}  # optional: named melodies; {hero} or {hero+5} (semitones) in a part
swing: {sixteenths: 0.3} # optional: every second sixteenth (or `eighths`) comes late; 1 is a full triplet feel
loudness: -14          # optional, -20 to -8: loudest 3 s in dB. -14 keeps all dynamics, -9 is as dense as club music
glue: 0.3              # optional, 0 to 1: gentle compression of the whole song, which binds the parts
purpose: commercial    # optional: stop if any instrument is not cleared for selling
parts:                 # one entry per voice
  melody: {instrument: clarinet44, volume: 1.0, length: 0.95, pan: 0.1, reverb: 0.3}
  bass: {instrument: contrabass44, volume: 0.8}
sections:
  A:
    bars: 2
    melody: "A4:1.5@84 D5:0.5 E5:1 | F5:3"
    bass: "D3:3@70 | [D2 A2]:3"
    tempo: 92          # optional: tempo of this section; [92, 60] slows down evenly from first to last beat
    auto: {melody: {volume: [0.3, 1], cutoff: [400, 16000]}}  # optional: values spread evenly over the section
form: [A, A]           # the order in which sections are played; sections can repeat

Notes are PITCH:BEATS. C4 is middle C; write sharps as F#4 and flats as Bb3.
  r:1          rest
  [C3 E3]:2    several notes together
  (Am7):2      a chord by name: the notes are chosen near `register`, moving little from chord to chord
  (C/E):2      the same with E as the lowest note. Known: m 7 maj7 m7 6 m6 9 maj9 m9 add9 sus2 sus4 7sus4
               dim dim7 m7b5 aug 5
  A4:1/3       fractions are allowed; triplets need them
  A4:1@90      velocity 1 to 127; it stays until the part changes it or the section ends (default 80)
  A4:1~        tie to the same pitch in the next note, also across a bar line or into the next section
Parts with `instrument: drums` or `dancedrums` use drum names as pitches: kick:1 [snare hat]:0.5@100 r:0.5
Separate bars with |. Every bar must add up to beats_per_bar and every part must fill `bars`.
A part that a section leaves out rests. `length` is the share of each note that sounds (staccato 0.5).
`pan` goes from -1 (left) to 1 (right); keep bass and lead near 0 and spread the others.
`reverb` from 0 to 1 is how far away a part sounds; leave it out for the instrument's own default.
More optional settings of a part; leave them out for the instrument's own way of playing:
  legato: true    joins single notes that touch (length 0.9 or more); a rest or repeated note breaks the slur
  vibrato: 15     cents, on notes longer than 0.4 s; 0 is off, 40 is operatic
  quick: 0.8      0 to 1, how promptly soft notes start; 0 lets violins swell in slowly, for pads
  strum: 20       milliseconds between the notes of a chord, lowest first
  register: C4    centre of the notes chosen for chord names (default C4)
  layer: battle   for games: parts of one layer share a file that the game can switch on and off
  tremolo: 12     strokes per second on every note longer than two strokes, as in agitated strings
  pedal: 4        piano and harp: the notes ring on and are damped together every 4 beats; change it with the harmony
  mute: 0.6       guitars and basses: palm mute, short and dark; put muted and open strokes in two parts
  players: 5      up to 16 players on every note, slightly apart and spread in stereo: sections and choirs
Effects of a part, all optional, applied in this order:
  drive: 0.3      0 to 1, from warm to heavily distorted; `amp: true` adds a guitar loudspeaker
  eq: {300: -3, 5000: 2}   dB at a frequency, about an octave wide; low_cut: 120 and high_cut: 9000 remove the ends
  comp: 0.4       0 to 1, evens out the level; on drums it makes the whole kit dense
  chorus: 0.4     0 to 1, wide and shimmering
  width: 1.4      0 mono, 1 unchanged, up to 2
  delay: [0.75, 0.25, 0.4]   echo after so many beats (at the `tempo` on top), its level, how much of it repeats
  gate: "x.xx.x.x"   chops the sound in sixteenths, x open and . closed; the pattern repeats from the start of the song
  duck: beat      side chain: turns this part down at every kick of the drum part named here; duck_db: 9, duck_time: 0.25
`auto` in a section moves volume (0 to 2, times the part's volume), cutoff (low-pass, Hz) or lowcut (high-pass, Hz):
  [300, 12000] opens over the section, [1, 1, 0] fades out in its second half. Afterwards the part is normal again.
The finished song is brought to a common loudness, so `volume` only sets the balance between parts.
"""


class ScoreError(ValueError):
    """Everything that stops a score from being played, one problem per line."""


@dataclass(frozen=True)
class Part:
    instrument: str
    volume: float = 1.0
    length: float = 0.95
    pan: float = 0.0
    reverb: float | None = None  # None here and below: the default of the instrument
    legato: bool | None = None
    vibrato: float | None = None
    quick: float | None = None
    strum: float | None = None
    register: int = 60
    players: int = 0  # 0: the default of the instrument
    layer: str = "base"
    tremolo: float = 0.0
    drive: float = 0.0  # from here on: `lnae.dsp.effects`
    amp: bool = False
    eq: dict[float, float] = field(default_factory=dict)
    low_cut: float | None = None
    high_cut: float = 0.0
    comp: float = 0.0
    chorus: float = 0.0
    width: float = 1.0
    delay: tuple[float, float, float] | None = None  # beats, level, share that repeats
    gate: str = ""
    duck: str | None = None  # the drum part whose kicks turn this one down
    duck_db: float = 9.0
    duck_time: float = 0.25
    mute: float = 0.0  # 0 to 1, the edge of the hand on the strings of guitars and basses
    pedal: float = 0.0  # beats between two changes of the sustain pedal; 0: not used


@dataclass(frozen=True)
class Note:
    beat: Fraction
    beats: Fraction
    pitch: int
    velocity: int
    part: str


@dataclass
class Score:
    title: str
    tempo: float
    beats_per_bar: Fraction
    parts: dict[str, Part]
    sections: list[tuple[str, int]]  # (name, bars) in playing order
    notes: list[Note]
    key: tuple[int, str] | None = None
    humanize: float = 0.5
    room: float = 1.4
    bars_text: dict[str, list[str]] = field(default_factory=dict)  # part -> text of every bar
    sync: list[tuple[Fraction, float]] = field(default_factory=list)  # (beat, second), rising
    loop: tuple[Fraction, Fraction] | None = None  # (first beat, beat after the last)
    purpose: str | None = None  # "commercial", "research" (allows the instruments in research/) or not said
    swing: tuple[Fraction, float] | None = None  # (beats of the swung note, 0 to 1)
    loudness: float = -14.0  # dB RMS of the loudest 3 s
    glue: float = 0.0
    auto: dict[str, list[tuple[str, list[tuple[Fraction, float]]]]] = field(default_factory=dict)  # part -> (what, points)

    def swung(self, beat: Fraction) -> Fraction:
        """Where a written beat is played. Triplets and other odd places stay where they are."""
        if self.swing is None or beat.denominator & (beat.denominator - 1):
            return beat
        unit, amount = self.swing
        inside = beat % (2 * unit)
        middle = unit * (1 + Fraction(str(amount)) / 3)  # where the second note of a pair falls
        late = inside * middle / unit if inside < unit else middle + (inside - unit) * (2 * unit - middle) / unit
        return beat - inside + late

    @property
    def beats(self) -> Fraction:
        return self.beats_per_bar * sum(bars for _, bars in self.sections)

    @property
    def seconds(self) -> float:
        return self.time(self.beats)

    def time(self, beat: Fraction | float) -> float:
        """Second at which a beat falls: straight lines between the sync points, `tempo` outside them."""
        beat = float(beat)
        if not self.sync:
            return beat * 60 / self.tempo
        after = bisect.bisect_right(self.sync, beat, key=lambda p: p[0])
        if 0 < after < len(self.sync):
            (b0, s0), (b1, s1) = self.sync[after - 1], self.sync[after]
            return s0 + (beat - float(b0)) * (s1 - s0) / float(b1 - b0)
        near, second = self.sync[0 if after == 0 else -1]
        return second + (beat - float(near)) * 60 / self.tempo

    def where(self, beat: Fraction) -> str:
        bar = int(beat / self.beats_per_bar)
        inside = bar
        for name, bars in self.sections:
            if inside < bars:
                return f"section {name} bar {inside + 1} (bar {bar + 1} of the song)"
            inside -= bars
        return f"bar {bar + 1}"


def pitch_number(name: str) -> int:
    match = PITCH.fullmatch(name)
    if not match:
        raise ValueError(f"{name!r} is not a pitch such as C4, F#3 or Bb2")
    step, accidental, octave = match.groups()
    return 12 * (int(octave) + 1) + STEPS[step] + {"#": 1, "b": -1, "": 0}[accidental]


def pitch_name(number: int) -> str:
    return f"{NAMES[number % 12]}{number // 12 - 1}"


def _bar(text: str, velocity: int, drums: bool) -> tuple[list[tuple[list[int] | str, Fraction, int, bool]], int]:
    events, at = [], 0
    text = text.strip()
    while at < len(text):
        match = TOKEN.match(text, at)
        if not match or (match.end() < len(text) and not text[match.end()].isspace()):
            raise ValueError(f"cannot read {text[at:].split()[0]!r}; expected PITCH:BEATS")
        what, beats, loud, tie = match.groups()
        velocity = int(loud) if loud else velocity
        if not 1 <= velocity <= 127:
            raise ValueError(f"velocity {velocity} is not between 1 and 127")
        try:
            top, _, bottom = beats.partition("/")
            length = Fraction(top) / Fraction(bottom or 1)
        except ZeroDivisionError:
            length = Fraction(0)
        if length <= 0:
            raise ValueError(f"{match.group()!r} has no length")
        names = what[1:-1].split() if what.startswith("[") else [what]
        if not names:
            raise ValueError("[] holds no notes")
        pitches: list[int] | str
        if what == "r":
            pitches = []
        elif what.startswith("(") and not drums:
            pitches = what[1:-1]  # voiced later, when the chord before it is known
            parse_chord(pitches)
        elif drums:
            unknown = [n for n in names if n not in DRUMS]
            if unknown:
                raise ValueError(f"{unknown[0]!r} is not a drum; use {', '.join(DRUMS)}")
            pitches = [DRUMS[n] for n in names]
        else:
            pitches = [pitch_number(n) for n in names]
        events.append((pitches, length, velocity, bool(tie)))
        at = match.end()
        while at < len(text) and text[at].isspace():
            at += 1
    return events, velocity


def _with_themes(text: str, themes: dict[str, str]) -> str:
    """Write out every {name}, moved by the given number of semitones."""
    def played(match: re.Match) -> str:
        name, shift = match.group(1), int(match.group(2) or 0)
        if name not in themes:
            raise ValueError(f"there is no theme {name!r}; known: {', '.join(themes) or 'none'}")
        return PITCH.sub(lambda p: pitch_name(pitch_number(p.group()) + shift), themes[name])

    return re.sub(r"\{\s*(\w+)\s*([+-]\d+)?\s*\}", played, text)


def _number(data: dict, key: str, default: float | None, low: float, high: float, where: str,
            problems: list[str]) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        problems.append(f"{where}{key} must be a number from {low:g} to {high:g}")
        return low
    return value


def _sync(raw: object, tempo: float, problems: list[str]) -> list[tuple[Fraction, float]]:
    if raw is None:
        return []
    try:
        points = sorted((Fraction(str(beat)), float(second)) for beat, second in raw.items())
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        problems.append("sync must map beats to seconds, such as {0: 0, 16: 7.21}")
        return []
    if not points or points[0][0] < 0 or not all(0 <= s < float("inf") for _, s in points):
        problems.append("sync needs beats and seconds of 0 or more")
        return []
    if points[0][1] - float(points[0][0]) * 60 / max(tempo, 1) < -1e-6:
        problems.append("sync: the first point comes too early for the tempo; add 0: 0")
    for (b0, s0), (b1, s1) in zip(points, points[1:]):
        if s1 <= s0 or not 20 <= 60 * float(b1 - b0) / (s1 - s0) <= 400:
            problems.append(f"sync from beat {b0} to {b1} needs a tempo outside 20 to 400")
    return points


EFFECT_KEYS = ("drive", "amp", "eq", "low_cut", "high_cut", "comp", "chorus", "width", "delay", "gate", "duck", "duck_db", "duck_time")
AUTOMATIC = {"volume": (0, 2), "cutoff": (30, 20000), "lowcut": (20, 15000)}  # what `auto` can move, and its limits


def _plain(value: object, low: float, high: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and low <= value <= high


def _effects(raw: dict, where: str, parts: dict, problems: list[str]) -> dict:
    """The effect settings of a part, checked."""
    limits = {"drive": (0, 1), "high_cut": (200, 20000), "low_cut": (20, 5000), "comp": (0, 1), "chorus": (0, 1), "width": (0, 2),
              "duck_db": (0, 40), "duck_time": (0.03, 2)}
    result = {key: _number(raw, key, None, *limits[key], where, problems) for key in limits if key in raw}
    if "amp" in raw:
        result["amp"] = raw["amp"]
        if not isinstance(raw["amp"], bool):
            problems.append(where + "amp must be true or false")
    if "eq" in raw:
        eq = raw["eq"]
        if isinstance(eq, dict) and all(_plain(hz, 20, 20000) and _plain(db, -24, 12) for hz, db in eq.items()):
            result["eq"] = {float(hz): float(db) for hz, db in eq.items()}
        else:
            problems.append(where + "eq must map Hz (20 to 20000) to dB (-24 to 12), such as {300: -3, 5000: 2}")
    if "delay" in raw:
        delay = raw["delay"]
        if (isinstance(delay, list) and len(delay) in (2, 3) and _plain(delay[0], 0.05, 4)
                and all(_plain(x, 0, 0.9) for x in delay[1:])):
            result["delay"] = (delay[0], delay[1], delay[2] if len(delay) == 3 else 0.35)
        else:
            problems.append(where + "delay must be [beats 0.05 to 4, level 0 to 0.9, repeats 0 to 0.9]")
    if "gate" in raw:
        result["gate"] = str(raw["gate"])
        if not re.fullmatch(r"[x.]{1,64}", result["gate"]) or "x" not in result["gate"]:
            problems.append(where + "gate must be a pattern in quotes such as \"x.xx\"")
            del result["gate"]
    if "duck" in raw:
        other = parts.get(raw["duck"]) if isinstance(raw["duck"], str) else None
        if isinstance(other, dict) and other.get("instrument") in KITS:
            result["duck"] = raw["duck"]
        else:
            problems.append(where + "duck must name a part that plays drums or dancedrums")
    return result


def _section_tempo(raw: object, name: str, problems: list[str]) -> tuple[float, float] | None:
    ends = raw if isinstance(raw, list) else [raw, raw]
    if len(ends) == 2 and all(_plain(x, 20, 300) for x in ends):
        return ends[0], ends[1]
    problems.append(f"section {name}: tempo must be a number from 20 to 300, or [first, last]")
    return None


def _section_auto(raw: object, name: str, parts: dict, problems: list[str]) -> dict[str, dict[str, list[float]]]:
    result: dict[str, dict[str, list[float]]] = {}
    for part, moves in raw.items() if isinstance(raw, dict) else [(None, None)]:
        if part not in parts or not isinstance(moves, dict):
            problems.append(f"section {name}: auto must be like {{part: {{volume: [0, 1]}}}}")
            continue
        for what, values in moves.items():
            low, high = AUTOMATIC.get(what, (0, 0))
            if what not in AUTOMATIC:
                problems.append(f"section {name}: auto cannot move {what!r}, only {', '.join(AUTOMATIC)}")
            elif not isinstance(values, list) or not 1 <= len(values) <= 64 or not all(_plain(v, low, high) for v in values):
                problems.append(f"section {name}: auto {part} {what} must be a list of numbers from {low} to {high}")
            else:
                result.setdefault(part, {})[what] = [float(v) for v in values]
    return result


def _tempo_map(sections: list[tuple[Fraction, Fraction, tuple[float, float] | None]], tempo: float) -> list[tuple[Fraction, float]]:
    """Points of `sync` from the tempo of each section (first beat, beats, tempo); steps of a beat within a change."""
    points, second = [(Fraction(0), 0.0)], 0.0
    for begin, beats, ends in sections:
        first, last = ends or (tempo, tempo)
        count = 1 if first == last else max(1, math.ceil(beats))
        for i in range(count):
            middle = first + (last - first) * (i + 0.5) / count
            second += float(beats) / count * 60 / middle
            points.append((begin + beats * (i + 1) / count, second))
    return points


def parse_score(text: str) -> Score:
    """Raises ScoreError listing every problem, so that one round of corrections can fix them all."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ScoreError(f"not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise ScoreError("the score must be a YAML mapping with title, tempo, parts, sections and form")
    problems = [f"unknown key {k!r}" for k in data
                if k not in ("title", "tempo", "beats_per_bar", "key", "humanize", "room", "sync", "parts",
                             "sections", "form", "loop", "purpose", "themes", "swing", "loudness", "glue")]
    tempo = _number(data, "tempo", None, 20, 300, "", problems)
    per_bar = Fraction(str(_number(data, "beats_per_bar", 4, 1, 16, "", problems)))
    humanize = _number(data, "humanize", 0.5, 0, 1, "", problems)
    room = _number(data, "room", 1.4, 0.3, 6, "", problems)
    loudness = _number(data, "loudness", -14, -20, -8, "", problems)
    glue = _number(data, "glue", 0, 0, 1, "", problems)
    swing, raw_swing = None, data.get("swing")
    if raw_swing is not None:
        if isinstance(raw_swing, dict) and len(raw_swing) == 1 and set(raw_swing) <= {"eighths", "sixteenths"}:
            unit = next(iter(raw_swing))
            swing = Fraction(1, 2 if unit == "eighths" else 4), _number(raw_swing, unit, None, 0, 1, "swing: ", problems)
        else:
            problems.append("swing must be like {eighths: 0.6} or {sixteenths: 0.3}")
    sync = _sync(data.get("sync"), tempo, problems)
    key = None
    if data.get("key") is not None:
        tonic, _, mode = str(data["key"]).partition(" ")
        if PITCH.fullmatch(tonic + "4") and mode in SCALES:
            key = pitch_number(tonic + "4") % 12, mode
        else:
            problems.append(f"key {data['key']!r} is not like 'D minor' or 'Bb major'")

    parts: dict[str, Part] = {}
    raw_parts, raw_sections, form = (data.get(k) for k in ("parts", "sections", "form"))
    if not isinstance(raw_parts, dict) or not raw_parts:
        problems.append("parts must name at least one part")
        raw_parts = {}
    for name, raw in raw_parts.items():
        where = f"part {name}: "
        if name in ("bars", "tempo", "auto") or not isinstance(raw, dict) or not isinstance(raw.get("instrument"), str):
            problems.append(where + "needs {instrument: name} and may not be called 'bars', 'tempo' or 'auto'")
            continue
        problems += [f"{where}unknown key {k!r}" for k in raw if k not in ("instrument", "volume", "length", "pan", "reverb",
                                                               "legato", "vibrato", "quick", "strum", "register",
                                                               "players", "layer", "tremolo", "pedal", "mute", *EFFECT_KEYS)]
        legato, register = raw.get("legato"), str(raw.get("register", "C4"))
        if legato is not None and not isinstance(legato, bool):
            problems.append(where + "legato must be true or false")
        if not PITCH.fullmatch(register):
            problems.append(where + "register must be a pitch such as C4")
            register = "C4"

        layer = str(raw.get("layer", "base"))
        if not re.fullmatch(r"\w[\w-]{0,30}", layer) or layer == "music":
            problems.append(where + "layer must be a short word of letters, digits, _ and -, other than 'music'")

        def optional(key: str, high: float) -> float | None:
            return _number(raw, key, 0.0, 0, high, where, problems) if key in raw else None

        parts[name] = Part(raw["instrument"], _number(raw, "volume", 1.0, 0, 2, where, problems),
                           _number(raw, "length", 0.95, 0.05, 1, where, problems),
                           _number(raw, "pan", 0.0, -1, 1, where, problems),
                           optional("reverb", 1), legato, optional("vibrato", 100), optional("quick", 1),
                           optional("strum", 200),
                           pitch_number(register), int(_number(raw, "players", 0, 0, 16, where, problems)),
                           layer, _number(raw, "tremolo", 0.0, 0, 20, where, problems),
                           mute=_number(raw, "mute", 0.0, 0, 1, where, problems), pedal=_number(raw, "pedal", 0.0, 0, 64, where, problems), **_effects(raw, where, raw_parts, problems))
    if not isinstance(raw_sections, dict) or not raw_sections:
        problems.append("sections must hold at least one section")
        raw_sections = {}
    raw_sections = {str(name): raw for name, raw in raw_sections.items()}  # YAML reads 1 as a number
    themes = data.get("themes") or {}
    if not isinstance(themes, dict) or not all(isinstance(v, str) and re.fullmatch(r"\w+", str(k))
                                               for k, v in themes.items()):
        problems.append("themes must map short names to music in quotes")
        themes = {}
    themes = {str(k): v.strip().strip("|") for k, v in themes.items()}
    tempos: dict[str, tuple[float, float] | None] = {}
    autos: dict[str, dict[str, dict[str, list[float]]]] = {}
    parsed: dict = {}  # section -> part -> list of bars
    for name, raw in raw_sections.items():
        bars = raw.get("bars") if isinstance(raw, dict) else None
        if isinstance(bars, bool) or not isinstance(bars, int) or not 1 <= bars <= 1000:
            problems.append(f"section {name}: needs `bars`, a whole number")
            continue
        parsed[name] = {}
        if "tempo" in raw:
            tempos[name] = _section_tempo(raw["tempo"], name, problems)
        if "auto" in raw:
            autos[name] = _section_auto(raw["auto"], name, raw_parts, problems)
        for part, music in raw.items():
            if part in ("bars", "tempo", "auto"):
                continue
            where = f"section {name}, part {part}"
            if part not in raw_parts or not isinstance(music, str):
                problems.append(f"{where}: must be listed under parts and hold text")
                continue
            try:
                music = _with_themes(music, themes)
            except ValueError as error:
                problems.append(f"{where}: {error}")
                continue
            texts = [t.strip() for t in music.strip().strip("|").split("|")]
            if len(texts) != bars:
                problems.append(f"{where}: has {len(texts)} bars, expected {bars}")
            velocity, result = 80, []
            drums = part in parts and parts[part].instrument in KITS
            for number, bar in enumerate(texts, 1):
                try:
                    events, velocity = _bar(bar, velocity, drums)
                    total = sum((e[1] for e in events), Fraction(0))
                    if total != per_bar:
                        raise ValueError(f"adds up to {float(total):g} beats, expected {float(per_bar):g}")
                    result.append((bar, events))
                except ValueError as error:
                    problems.append(f"{where}, bar {number}: {error}")
            parsed[name][part] = result
    if not isinstance(form, list) or not form:
        problems.append("form must list the sections in playing order")
        form = []
    form = [str(name) for name in form]
    if tempos and sync:
        problems.append("use either sync or the tempo of sections, not both")
    loop, purpose = data.get("loop"), data.get("purpose")
    if loop is not None:
        loop = [str(name) for name in loop] if isinstance(loop, list) else []
        if len(loop) != 2 or not set(loop) <= set(form):
            problems.append("loop must be [first section, last section], both listed in form")
        elif form.index(loop[0]) > len(form) - 1 - form[::-1].index(loop[1]):
            problems.append("loop: the last section comes before the first")
    if purpose not in (None, "research", "commercial"):
        problems.append("purpose must be research or commercial")
    problems += [f"form: there is no section {n!r}" for n in dict.fromkeys(form) if n not in raw_sections]
    if problems:
        raise ScoreError("\n".join(problems))
    sections = [(n, raw_sections[n]["bars"]) for n in form]
    if per_bar * sum(b for _, b in sections) > MAX_BEATS:
        raise ScoreError(f"the song is longer than {MAX_BEATS} beats")

    span = None
    if loop is not None:
        first, last = form.index(loop[0]), len(form) - form[::-1].index(loop[1])
        span = (per_bar * sum(b for _, b in sections[:first]), per_bar * sum(b for _, b in sections[:last]))
    auto: dict[str, list[tuple[str, list[tuple[Fraction, float]]]]] = {}
    places, beat = [], Fraction(0)
    for name in form:
        beats = per_bar * raw_sections[name]["bars"]
        places.append((beat, beats, tempos.get(name)))
        for part, moves in autos.get(name, {}).items():
            for what, values in moves.items():
                last = max(1, len(values) - 1)
                points = [(beat + beats * i / last, v) for i, v in enumerate(values)]
                if len(values) == 1:
                    points.append((beat + beats, values[0]))
                auto.setdefault(part, []).append((what, points))
        beat += beats
    if tempos:
        sync = _tempo_map(places, tempo)
    notes: list[Note] = []
    bars_text: dict[str, list[str]] = {}
    for part in parts:
        texts, beat = [], Fraction(0)
        chord: tuple[str, list[int]] | None = None  # the last chord name and its notes
        waiting: dict[int, int] = {}  # pitch -> index of a tied note that may continue
        for name in form:
            bars = parsed[name].get(part) or [("", [([], per_bar, 80, False)])] * raw_sections[name]["bars"]
            for bar_text, events in bars:
                texts.append(bar_text)
                for pitches, length, velocity, tied in events:
                    if isinstance(pitches, str):
                        if chord is None or chord[0] != pitches:
                            chord = pitches, voice(pitches, parts[part].register, chord and chord[1])
                        pitches = chord[1]
                    still = {}
                    for pitch in pitches:
                        if pitch in waiting:
                            index = waiting[pitch]
                            old = notes[index]
                            notes[index] = Note(old.beat, old.beats + length, pitch, old.velocity, part)
                        else:
                            index = len(notes)
                            notes.append(Note(beat, length, pitch, velocity, part))
                        if tied:
                            still[pitch] = index
                    waiting = still
                    beat += length
        bars_text[part] = texts
    if not notes:
        raise ScoreError("the score holds no notes")
    return Score(str(data.get("title") or "Untitled"), tempo, per_bar, parts, sections, notes, key,
                 humanize, room, bars_text, sync, span, purpose, swing, loudness, glue, auto)


def _longest_repeat(bars: list[str]) -> int:
    """Longest run of equal bars; bars of rests do not count."""
    run = longest = 1
    for before, now in zip(bars, bars[1:]):
        rests = all(note.startswith("r:") for note in now.split())
        run = run + 1 if now == before and not rests else 1
        longest = max(longest, run)
    return longest


def review(score: Score, ranges: dict[str, tuple[float, float]]) -> tuple[list[str], list[str]]:
    """(warnings, facts). Warnings are worth a look, not necessarily wrong.

    `ranges` holds the recorded pitch range of every known instrument.
    """
    warnings, facts = [], []

    def warn(kind: str, places: list[str]) -> None:
        if places:
            more = f" and {len(places) - 4} more" if len(places) > 4 else ""
            warnings.append(f"{kind}: " + "; ".join(places[:4]) + more)

    facts.append(f"{score.seconds:.0f} s, {sum(b for _, b in score.sections)} bars, {len(score.notes)} notes")
    for name, part in score.parts.items():
        own = [n for n in score.notes if n.part == name]
        if not own:
            warnings.append(f"part {name} never plays")
            continue
        if part.instrument in KITS:
            names = [drum for drum, number in DRUMS.items() if any(n.pitch == number for n in own)]
            facts.append(f"part {name}: {len(own)} hits on {', '.join(names)}")
            if _longest_repeat(score.bars_text[name]) >= 8:
                warnings.append(f"part {name} plays the same bar 8 or more times in a row; add a fill")
            continue
        low, high = min(n.pitch for n in own), max(n.pitch for n in own)
        facts.append(f"part {name}: {len(own)} notes, {pitch_name(low)} to {pitch_name(high)}, "
                     f"velocity {min(n.velocity for n in own)} to {max(n.velocity for n in own)}")
        if abs(part.pan) > 0.4 and sum(n.pitch < 48 for n in own) > len(own) / 2:
            warnings.append(f"part {name} is mostly bass but panned to one side; bass belongs near 0")
        bottom, top = ranges[part.instrument]
        warn(f"part {name} leaves the recorded range {pitch_name(int(bottom))} to {pitch_name(int(top))} "
             f"of {part.instrument}",
             [f"{pitch_name(n.pitch)} in {score.where(n.beat)}" for n in own if not bottom <= n.pitch <= top])
        longest = _longest_repeat(score.bars_text[name])
        if longest >= 4:
            warnings.append(f"part {name} plays the same bar {longest} times in a row")
    clashes, mud = [], []
    pitched = [n for n in score.notes if score.parts[n.part].instrument not in (*KITS, *TEXTURES)]
    ordered = sorted(pitched, key=lambda n: n.beat)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b.beat >= a.beat + a.beats:
                break
            together = min(a.beat + a.beats, b.beat + b.beats) - b.beat
            low, high = sorted((a.pitch, b.pitch))
            place = f"{pitch_name(low)} and {pitch_name(high)} in {score.where(b.beat)}"
            if together >= 1 and high - low in (1, 13):
                clashes.append(place)
            if together >= 1 and high < 48 and 0 < high - low < 5:
                mud.append(place)
    warn("semitone clash held for a beat or more", clashes)
    warn("close interval in the bass sounds muddy", mud)
    if score.loop:
        begin, end = score.loop
        facts.append(f"loops from {score.time(begin):.1f} s to {score.time(end):.1f} s")
        warn("a tie crosses the edge of the loop and is cut there",
             [f"{n.part} in {score.where(n.beat)}" for n in score.notes
              if any(n.beat < edge < n.beat + n.beats for edge in (begin, end))])
    if score.key and pitched:
        tonic, mode = score.key
        scale = {(tonic + step) % 12 for step in SCALES[mode]}
        outside = [n for n in pitched if n.pitch % 12 not in scale]
        facts.append(f"{100 * len(outside) / len(pitched):.0f}% of the notes are outside the key"
                     + (f", first {pitch_name(outside[0].pitch)} in {score.where(outside[0].beat)}"
                        if outside else ""))
    return warnings, facts


def _strokes(note: MidiNote, speed: float, chance: random.Random) -> list[MidiNote]:
    """A long note as tremolo: separate strokes, every other one a little softer, none quite like another."""
    count = round(note.duration * speed)
    if speed <= 0 or count < 2:
        return [note]
    step = note.duration / count
    return [replace(note, start=note.start + i * step + (0.08 * step * chance.uniform(-1, 1) if i else 0.0),
                    duration=0.85 * step,
                    velocity=min(max(round(note.velocity - 5 * (i % 2) + 4 * chance.uniform(-1, 1)), 1), 127))
            for i in range(count)]


def score_notes(score: Score, seed: int = 0, strums: dict[str, float] | None = None,
                span: tuple[Fraction, Fraction] | None = None) -> dict[str, list[MidiNote]]:
    """Notes of every part in seconds. `humanize` 1 means up to 12 ms and 6 velocity steps.

    `strums` holds the default strum in ms of each instrument. With `span`, only the notes that start
    between these two beats are returned, ending with it, but played exactly as in the whole song.
    """
    chance = random.Random(seed)
    result: dict[str, list[MidiNote]] = {name: [] for name in score.parts}
    together: dict[tuple[str, Fraction], list[int]] = {}
    for n in score.notes:
        together.setdefault((n.part, n.beat), []).append(n.pitch)
    for n in score.notes:
        part = score.parts[n.part]
        strum = part.strum if part.strum is not None else (strums or {}).get(part.instrument, 0.0)
        shift = 0.012 * score.humanize * chance.uniform(-1, 1)
        accent = 4 * score.humanize if n.beat % score.beats_per_bar == 0 else 0
        shift += strum / 1000 * sorted(together[n.part, n.beat]).index(n.pitch)
        velocity = round(n.velocity + accent + 6 * score.humanize * chance.uniform(-1, 1))
        start = score.time(score.swung(n.beat))
        end = score.swung(n.beat + n.beats) if span is None else min(score.swung(n.beat + n.beats), span[1])
        length = (score.time(end) - start) * part.length
        if part.pedal:
            step = Fraction(part.pedal).limit_denominator(64)
            lifted = (n.beat // step + 1) * step
            lifted = min(lifted, score.beats if span is None else span[1])
            length = max(length, score.time(lifted) - start - 0.02)
        note = MidiNote(max(0.0, start + shift), length, n.pitch, min(max(velocity, 1), 127), 0)
        if span is None or span[0] <= n.beat < span[1]:
            result[n.part] += _strokes(note, part.tremolo, random.Random(f"{n.part} {n.beat} {n.pitch}"))
    return result
