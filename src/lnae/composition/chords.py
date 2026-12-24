"""Chord names to notes, with inversions chosen so that voices move as little as possible."""

from __future__ import annotations

import re

ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = {  # semitones above the root; ninth chords leave out the fifth
    "": (0, 4, 7), "m": (0, 3, 7), "5": (0, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10), "mmaj7": (0, 3, 7, 11), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "9": (0, 4, 10, 14), "maj9": (0, 4, 11, 14), "m9": (0, 3, 10, 14), "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14), "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10),
    "dim": (0, 3, 6), "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10), "aug": (0, 4, 8),
}
_NAME = re.compile(r"([A-G])([#b]?)([^/]*)(?:/([A-G])([#b]?))?")


def _pitch_class(letter: str, accidental: str) -> int:
    return (ROOTS[letter] + {"#": 1, "b": -1, "": 0}[accidental]) % 12


def parse_chord(name: str) -> tuple[tuple[int, ...], int | None]:
    """(pitch classes, pitch class of a bass written after a slash)."""
    match = _NAME.fullmatch(name.strip())
    quality = match and match[3].replace("min", "m").replace("M7", "maj7").replace("M9", "maj9")
    if not match or quality not in QUALITIES:
        known = ", ".join(f"C{q}" for q in QUALITIES)
        raise ValueError(f"({name}) is not a known chord; use names such as {known} or C/E")
    root = _pitch_class(match[1], match[2])
    bass = _pitch_class(match[4], match[5]) if match[4] else None
    return tuple((root + step) % 12 for step in QUALITIES[quality]), bass


def voice(name: str, centre: int, before: list[int] | None) -> list[int]:
    """Notes of the chord around `centre`, as close as possible to the voicing `before`."""
    classes, bass = parse_chord(name)
    unique = sorted(set(classes))
    options = []
    for lowest in range(centre - 14, centre + 6):
        if lowest % 12 not in unique:
            continue
        notes = [lowest]
        while len(notes) < len(unique):
            notes.append(next(p for p in range(notes[-1] + 1, notes[-1] + 13)
                              if p % 12 in unique and p % 12 not in {n % 12 for n in notes}))
        options.append(notes)

    def cost(notes: list[int]) -> float:
        distance = abs(sum(notes) / len(notes) - centre)
        clusters = sum(b - a == 1 for a, b in zip(notes, notes[1:]))
        if before is None:
            return distance + 12 * clusters
        moves = (sum(min(abs(n - old) for old in before) for n in notes)
                 + sum(min(abs(n - old) for n in notes) for old in before)) / 2
        return moves + 0.7 * distance + 12 * clusters

    best = min(options, key=cost)
    if bass is not None:
        below = next(p for p in range(best[0], best[0] - 13, -1) if p % 12 == bass)
        best = sorted({below, *best})
    return best
