"""Read the notes of a Standard MIDI File (format 0 or 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DRUM_CHANNEL = 9  # "channel 10" in one-based numbering
SUSTAIN_PEDAL = 64


@dataclass(frozen=True)
class MidiNote:
    start: float  # seconds
    duration: float  # seconds, including any time held by the sustain pedal
    pitch: int
    velocity: int
    channel: int


def _varlen(data: bytes, at: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[at]
        value, at = value << 7 | byte & 0x7F, at + 1
        if byte < 0x80:
            return value, at


def _track_events(data: bytes) -> list[tuple[int, int, bytes]]:
    """(tick, status, payload) of channel messages; tempo changes have status 0x51."""
    events, at, tick, running = [], 0, 0, 0
    while at < len(data):
        delta, at = _varlen(data, at)
        tick += delta
        status = data[at]
        if status >= 0x80:
            at += 1
        else:
            status = running  # the previous status applies again
        if status == 0xFF:
            kind = data[at]
            size, at = _varlen(data, at + 1)
            if kind == 0x51:
                events.append((tick, 0x51, data[at : at + size]))
            at += size
            if kind == 0x2F:
                break
        elif status in (0xF0, 0xF7):
            size, at = _varlen(data, at)
            at += size
        elif 0x80 <= status < 0xF0:
            running = status
            size = 1 if status >> 4 in (0xC, 0xD) else 2
            events.append((tick, status, data[at : at + size]))
            at += size
        else:
            raise ValueError(f"unexpected MIDI status byte 0x{status:02x}")
        if at > len(data):  # slices do not raise when they run past the end
            raise IndexError
    return events


def read_midi(path: str | Path) -> list[MidiNote]:
    """All notes in order of start time. Pitch bend and other controllers are ignored."""
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError(f"{path}: not a Standard MIDI File")
    layout, _, division = (int.from_bytes(data[i : i + 2], "big") for i in (8, 10, 12))
    if layout > 1 or division & 0x8000:
        raise ValueError(f"{path}: only format 0 and 1 with ticks per beat are supported")
    events, at, track = [], 8 + int.from_bytes(data[4:8], "big"), 0
    try:
        while at + 8 <= len(data):
            size = int.from_bytes(data[at + 4 : at + 8], "big")
            if at + 8 + size > len(data):
                raise IndexError
            if data[at : at + 4] == b"MTrk":
                events += [(tick, track, *rest) for tick, *rest in _track_events(data[at + 8 : at + 8 + size])]
                track += 1
            at += 8 + size
    except IndexError as error:
        raise ValueError(f"{path}: truncated MIDI track") from error
    events.sort(key=lambda e: e[:2])  # stable: keeps the order within a track

    notes: list[MidiNote] = []
    sounding: dict[tuple[int, int, int], list[tuple[float, int]]] = {}  # (track, channel, pitch)
    pedalled: dict[int, list[tuple[float, int, int]]] = {}  # channel -> notes only the pedal holds
    seconds, last_tick, per_tick = 0.0, 0, 0.5 / division  # 120 beats per minute until told otherwise

    def finish(start: float, velocity: int, pitch: int, channel: int) -> None:
        if seconds > start:
            notes.append(MidiNote(start, seconds - start, pitch, velocity, channel))

    for tick, track, status, payload in events:
        seconds, last_tick = seconds + (tick - last_tick) * per_tick, tick
        if status == 0x51:
            per_tick = int.from_bytes(payload, "big") / 1e6 / division
            continue
        kind, channel = status >> 4, status & 0xF
        if kind == 0xB and payload[0] == SUSTAIN_PEDAL:
            if payload[1] >= 64:
                pedalled.setdefault(channel, [])
            else:
                for held in pedalled.pop(channel, []):
                    finish(*held, channel)
        elif kind in (0x8, 0x9):
            pitch, velocity = payload
            queue = sounding.setdefault((track, channel, pitch), [])
            if kind == 0x9 and velocity > 0:
                for held in [h for h in pedalled.get(channel, []) if h[2] == pitch]:
                    pedalled[channel].remove(held)  # struck again
                    finish(*held, channel)
                queue.append((seconds, velocity))
            elif queue:
                start, struck = queue.pop(0)
                if channel in pedalled:
                    pedalled[channel].append((start, struck, pitch))
                else:
                    finish(start, struck, pitch, channel)
    for (_, channel, pitch), queue in sounding.items():  # never released: stop at the last event
        for start, velocity in queue:
            finish(start, velocity, pitch, channel)
    for channel, held_notes in pedalled.items():
        for held in held_notes:
            finish(*held, channel)
    return sorted(notes, key=lambda n: (n.start, n.pitch))
