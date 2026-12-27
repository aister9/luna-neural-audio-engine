"""Music for games: seamless loops, layers that can be switched on and off, and cues for changing music."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from lnae.audio.export import add_loop, find_ffmpeg, write_ogg
from lnae.audio.wav import write_wav
from lnae.composition.score import Score
from lnae.dsp.mixing import lufs

LEAD = 0.05  # seconds rendered before a stretch, because humanised notes may come early


@dataclass
class Looped:
    """One file per layer; samples `start` to `end` repeat for ever."""

    layers: dict[str, Tensor]  # [2, T] each, all of one length
    start: int
    end: int


def last_sound(audio: Tensor, below: float = 1e-3) -> int:
    """Samples until [2, T] stays under `below` times its peak (60 dB)."""
    loud = (audio.abs().amax(0) > below * audio.abs().max()).nonzero()
    return int(loud[-1]) + 1 if len(loud) else 0


def join(intro: dict[str, Tensor], body: dict[str, Tensor], begin: int, length: int, lead: int) -> Looped:
    """Place the looped stretch again and again, each time over the ringing end of the time before.

    `intro` starts at sample 0. `body` starts `lead` samples before the loop, holds one pass and rings out.
    The file loops from the moment when everything before has died away, not from the first bar of
    the loop: from there on, one pass equals the next, so the jump back is inaudible.
    """
    tail = max([0, *(last_sound(a) - begin for a in intro.values()),
                *(last_sound(a) - lead - length for a in body.values())])
    start, end = begin + tail, begin + tail + length
    layers = {}
    for name in body:
        audio = torch.zeros(2, end + lead)
        if name in intro:
            first = intro[name][:, : audio.shape[1]]
            audio[:, : first.shape[1]] += first
        for at in range(begin - lead, audio.shape[1], length):
            piece = body[name][:, max(0, -at):]
            to = max(0, at)
            piece = piece[:, : audio.shape[1] - to]
            audio[:, to : to + piece.shape[1]] += piece
        layers[name] = audio
    return Looped(layers, start, end)


def seal(audio: Tensor, start: int, end: int, rate: int) -> Tensor:
    """Cut after the loop and blend its last 20 ms into what precedes its start, removing any last difference."""
    audio, size = audio[:, :end].clone(), min(rate // 50, start)
    if size:
        fade = torch.linspace(0, 1, size)
        audio[:, end - size : end] = audio[:, end - size : end] * (1 - fade) + audio[:, start - size : start] * fade
    return audio


def bar_times(score: Score, rate: int, loop: tuple[int, int] | None = None) -> list[dict]:
    """Every bar line of the music file: its section and sample, for changing music on a bar line.

    With a loop the file goes a little way into the second pass, and the ending is a file of its own.
    """
    result, beat = [], 0.0
    for name, bars in score.sections:
        for bar in range(bars):
            result.append({"sample": round(score.time(beat) * rate), "section": name, "bar": bar + 1})
            beat += float(score.beats_per_bar)
    if loop and score.loop:
        begin, end = (round(score.time(b) * rate) for b in score.loop)
        again = [{**bar, "sample": bar["sample"] + end - begin} for bar in result if begin <= bar["sample"] < end]
        result = [bar for bar in result if bar["sample"] < end] + [bar for bar in again if bar["sample"] < loop[1]]
    return result


def write_files(folder: Path, name: str, audio: Tensor, rate: int, loop: tuple[int, int] | None) -> list[str]:
    """The sound as WAV and, with ffmpeg, Ogg; loops also as an intro and a loop file for engines without loop points."""
    wav = folder / f"{name}.wav"
    write_wav(wav, audio, rate)
    if loop:
        add_loop(wav, *loop, rate)
    files = [wav]
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        files.append(write_ogg(wav, ffmpeg, (loop[0], loop[1] - loop[0]) if loop else None))
    if loop:
        for part, piece in (("intro", audio[:, : loop[0]]), ("loop", audio[:, loop[0] : loop[1]])):
            extra = folder / "split" / f"{name}_{part}.wav"
            if piece.shape[1]:
                write_wav(extra, piece, rate)
                files.append(extra)
    return [f.relative_to(folder).as_posix() for f in files]


def write_cues(folder: Path, score: Score, rate: int, loop: tuple[int, int] | None, layers: list[str],
               full: Tensor, files: dict[str, list[str]], commercial: bool) -> None:
    cues = {"title": score.title, "sample_rate": rate, "tempo": score.tempo,
            "beats_per_bar": float(score.beats_per_bar), "loudness_lufs": round(lufs(full, rate), 1),
            "loop": {"start": loop[0], "end": loop[1]} if loop else None, "layers": layers, "files": files,
            "commercial_use": commercial, "bars": bar_times(score, rate, loop)}
    (folder / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=1), encoding="utf-8")
