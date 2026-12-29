"""Effects for one part of a mix, worked off in pieces so that little memory is needed.

A curve is a list of (second, value) points, joined by straight lines and constant outside them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from lnae.dsp.mixing import _convolved

Curve = list[tuple[float, float]]
_PIECE = 2**17


@dataclass
class Effects:
    """What happens to a part, in this order. Everything is off at first."""

    drive: float = 0.0  # 0 to 1: from warm to heavily distorted
    amp: bool = False  # the sound of a guitar loudspeaker after the drive
    eq: dict[float, float] = field(default_factory=dict)  # Hz -> dB, each about one octave wide
    low_cut: float = 0.0  # Hz
    high_cut: float = 0.0  # Hz, 0 is off
    comp: float = 0.0  # 0 to 1: evens out loud and quiet
    chorus: float = 0.0  # 0 to 1
    filter: list[tuple[str, Curve]] = field(default_factory=list)  # ("low" or "high" cut-off, log2 of Hz over time)
    volume: list[Curve] = field(default_factory=list)  # gains that are multiplied
    width: float = 1.0  # 0 mono, 1 unchanged, 2 as wide as it gets
    delay: tuple[float, float, float] | None = None  # seconds, level, share that repeats again
    duck: list[Curve] = field(default_factory=list)  # gains after the delay, such as a side chain


def follow(curve: Curve, start: int, length: int, rate: int) -> Tensor:
    """Values of a curve at `length` samples from sample `start`."""
    at = torch.tensor([p[0] for p in curve], dtype=torch.float64)
    values = torch.tensor([p[1] for p in curve], dtype=torch.float64)
    if len(curve) == 1:
        return values.float().expand(length)
    time = (start + torch.arange(length, dtype=torch.float64)) / rate
    right = torch.searchsorted(at, time, right=True).clamp(1, len(curve) - 1)
    share = ((time - at[right - 1]) / (at[right] - at[right - 1]).clamp_min(1e-9)).clamp(0, 1)
    return torch.lerp(values[right - 1], values[right], share).float()


def apply_curve(audio: Tensor, curve: Curve, rate: int) -> Tensor:
    """Multiply [..., T] by a curve, in place."""
    for start in range(0, audio.shape[-1], _PIECE):
        piece = audio[..., start : start + _PIECE]
        piece *= follow(curve, start, piece.shape[-1], rate)
    return audio


def ducking(hits: list[float], depth_db: float, seconds: float) -> Curve:
    """The gain of a side chain: down within 4 ms before every hit, and back after `seconds`."""
    low = 10 ** (-depth_db / 20)
    curve: Curve = []
    hits = sorted(hits)
    for i, hit in enumerate(hits):
        if i and hit - hits[i - 1] < 0.02:
            continue
        curve = [p for p in curve if p[0] < hit - 0.004]
        # Reach the turning point from wherever the last recovery had come to.
        before = curve[-1][1] if curve and curve[-1][1] < 1 else 1.0
        curve += [(hit - 0.004, before), (hit, low)]
        for step in range(1, 9):
            share = step / 8
            curve.append((hit + seconds * share, low + (1 - low) * math.sin(math.pi / 2 * share) ** 2))
    return curve


def gate(pattern: str, times: list[float]) -> Curve:
    """Open and closed steps, one per interval of `times`; the pattern repeats. `x` is open, `.` closed."""
    curve: Curve = []
    for i, (begin, end) in enumerate(zip(times, times[1:])):
        value = 1.0 if pattern[i % len(pattern)] == "x" else 0.0
        edge = min(0.004, (end - begin) / 4)
        curve += [(begin + edge, value), (end - edge, value * 0.7)]
    return curve


def _tone_kernel(effects: Effects, rate: int) -> Tensor | None:
    """The equaliser and both cuts as one zero-phase filter."""
    if not (effects.eq or effects.low_cut or effects.high_cut or effects.amp):
        return None
    taps = 2 ** math.ceil(math.log2(rate / 6))
    octave = torch.fft.rfftfreq(taps, 1 / rate).clamp_min(1).log2()
    decibels = torch.zeros_like(octave)
    for hertz, db in effects.eq.items():
        decibels += db * torch.exp(-2.8 * (octave - math.log2(hertz)).square())
    if effects.amp:  # a closed 12-inch loudspeaker: thump at 110 Hz, bite at 2.8 kHz, nothing above 5 kHz
        decibels += 4 * torch.exp(-2 * (octave - math.log2(110)).square()) - 4 * torch.exp(-2 * (octave - math.log2(450)).square())
        decibels += 6 * torch.exp(-2 * (octave - math.log2(2800)).square())
        decibels -= 24 * torch.nn.functional.softplus(4 * (octave - math.log2(5000))) / 4
        decibels -= 18 * torch.nn.functional.softplus(4 * (math.log2(75) - octave)) / 4
    gain = 10 ** (decibels.clamp_min(-90) / 20)
    if effects.low_cut:
        gain = gain * torch.sigmoid(12 * (octave - math.log2(effects.low_cut)))
    if effects.high_cut:
        gain = gain * torch.sigmoid(8 * (math.log2(effects.high_cut) - octave))
    return torch.fft.irfft(gain, taps).roll(taps // 2) * torch.hann_window(taps)


def _filtered(audio: Tensor, kernel: Tensor) -> Tensor:
    result, middle = torch.zeros_like(audio), kernel.shape[-1] // 2
    for start, piece in _convolved(audio, kernel):
        begin = start - middle
        piece = piece[..., max(0, -begin) :][..., : audio.shape[-1] - max(0, begin)]
        result[..., max(0, begin) : max(0, begin) + piece.shape[-1]] += piece
    return result


def _driven(audio: Tensor, amount: float) -> Tensor:
    """Soft clipping at four times the sample rate, so that what it adds does not fold back.

    The push follows the loudest moment of the part, so quiet instruments distort like loud ones.
    """
    loudest = float(audio.abs().max())
    if loudest < 1e-6:
        return audio
    push = 40.0**amount / loudest
    edge, step = 2048, 2**16
    result = torch.empty_like(audio)
    ramp = torch.linspace(0, 1, edge // 2)
    window = torch.cat([ramp, torch.ones(step + edge), ramp.flip(0)])
    for start in range(0, audio.shape[-1], step):
        begin, end = start - edge, start + step + edge
        piece = audio[..., max(0, begin) : end]
        piece = torch.nn.functional.pad(piece, (max(0, -begin), step + 2 * edge - piece.shape[-1] - max(0, -begin))) * window
        size = piece.shape[-1]
        fine = torch.tanh(push * torch.fft.irfft(torch.fft.rfft(piece), 4 * size) * 4)
        kept = torch.fft.irfft(torch.fft.rfft(fine)[..., : size // 2 + 1], size) / 4
        part = kept[..., edge : edge + step][..., : audio.shape[-1] - start]
        result[..., start : start + part.shape[-1]] = part
    return result * loudest / math.tanh(max(1.0, 40.0**amount)) / (1 + 0.8 * amount)


def compressor_gain(audio: Tensor, amount: float, rate: int) -> Tensor:
    """Gain for every sample of [T] or [2, T] that turns down what is above the sound's own middle level.

    Quickly down and slowly up; the average level stays.
    """
    block = 128
    mono = audio if audio.dim() == 1 else audio.abs().amax(0)
    count = -(-mono.shape[-1] // block)
    peaks = torch.nn.functional.pad(mono.abs(), (0, count * block - mono.shape[-1])).view(count, block).amax(1)
    sounding = peaks[peaks > 0.02 * peaks.max()]
    if not len(sounding) or float(peaks.max()) == 0:
        return audio.new_ones(audio.shape[-1])
    threshold = 20 * math.log10(float(sounding.median())) - 6 * amount
    over = (20 * peaks.clamp_min(1e-6).log10() - threshold).clamp_min(0) * (0.8 * amount)
    down, up = math.exp(-block / rate / 0.006), math.exp(-block / rate / 0.12)
    cut, cuts = 0.0, []
    for want in over.tolist():
        cut = want + (cut - want) * (down if want > cut else up)
        cuts.append(cut)
    cuts = torch.tensor(cuts)
    made_up = float(cuts[peaks > 0.02 * peaks.max()].mean())
    gain = 10 ** ((made_up - cuts) / 20)
    points = torch.cat([gain, gain[-1:]])[None, None]
    fine = torch.nn.functional.interpolate(points, size=count * block + 1, mode="linear", align_corners=True)
    return fine[0, 0, : audio.shape[-1]]


def _chorused(audio: Tensor, amount: float, rate: int) -> Tensor:
    """[2, T]: two slowly moving copies, one on each side."""
    result = audio.clone()
    length = audio.shape[1]
    for start in range(0, length, _PIECE):
        place = torch.arange(start, min(length, start + _PIECE), dtype=torch.float64)
        for side, (speed, first) in enumerate(((0.63, 0.0), (0.81, 0.4))):
            late = place - rate * (0.012 + 0.004 * torch.sin(2 * math.pi * (speed * place / rate + first)))
            left = late.floor().long()
            share = (late - left).float()
            copy = torch.lerp(audio[side, left.clamp_min(0)], audio[side, (left + 1).clamp(0, length - 1)], share) * (left >= 0)
            result[side, start : start + len(place)] += 0.8 * amount * copy
    return result / (1 + 0.64 * amount**2) ** 0.5


def _swept(audio: Tensor, kind: str, curve: Curve, rate: int) -> Tensor:
    """A cut-off that moves: filters of 23 ms that fade into each other."""
    hop, taps = 512, 1024
    window = torch.hann_window(2 * hop)
    octave = torch.fft.rfftfreq(taps, 1 / rate).clamp_min(1).log2()
    result = torch.zeros_like(audio)
    length = audio.shape[-1]
    for first in range(0, length // hop + 2, 256):
        starts = (torch.arange(first, min(first + 256, length // hop + 2)) - 1) * hop
        begin, end = int(starts[0]), int(starts[-1]) + 2 * hop
        piece = torch.nn.functional.pad(audio[..., max(0, begin) : end], (max(0, -begin), max(0, end - length)))
        cut = torch.stack([follow(curve, int(s) + hop, 1, rate)[0] for s in starts])[:, None]
        gain = torch.sigmoid((8 if kind == "low" else -8) * (cut - octave))
        kernels = torch.fft.irfft(gain, taps).roll(taps // 2, -1) * torch.hann_window(taps)
        frames = piece.unfold(-1, 2 * hop, hop) * window
        shaped = torch.fft.irfft(torch.fft.rfft(frames, 2 * taps) * torch.fft.rfft(kernels, 2 * taps), 2 * taps)
        for i, s in enumerate(starts.tolist()):
            at = s - taps // 2
            low, high = max(0, at), min(length, at + 2 * taps)
            if high > low:
                result[..., low:high] += shaped[..., i, low - at : high - at]
    return result


def _echoed(audio: Tensor, seconds: float, level: float, again: float, rate: int) -> Tensor:
    """[2, T]: echoes that change sides and get duller, until they are 45 dB down."""
    step = max(1, round(seconds * rate))
    count = 1 if again <= 0 else min(12, max(1, math.ceil(math.log(0.0056 / max(level, 1e-3)) / math.log(min(again, 0.8)))))
    result = torch.nn.functional.pad(audio, (0, count * step))
    echo = audio.mean(0)
    kernel = _tone_kernel(Effects(low_cut=250, high_cut=5500), rate)
    for i in range(1, count + 1):
        if i <= 3:
            echo = _filtered(echo, kernel)
        side = i % 2
        size = level * min(again, 0.8) ** (i - 1)
        for channel in range(2):
            part = result[channel, i * step : i * step + len(echo)]
            part.add_(echo, alpha=size * (1.2 if channel == side else 0.35))
    return result


def apply_effects(audio: Tensor, effects: Effects, rate: int) -> Tensor:
    """[T] or [2, T] -> the same, or [2, T] and longer if the effects need it."""
    if effects.drive:
        if effects.amp:  # guitar amplifiers push the middle and cut the bass before they distort, or chords turn to mud
            push = effects.drive
            audio = _filtered(audio, _tone_kernel(Effects(eq={1200: 13 * push, 170: -8 * push}, low_cut=50 + 90 * push), rate))
        audio = _driven(audio, effects.drive)
    kernel = _tone_kernel(effects, rate)
    if kernel is not None:
        audio = _filtered(audio, kernel)
    if effects.comp:
        audio = audio * compressor_gain(audio, effects.comp, rate)
    if audio.dim() == 1 and (effects.chorus or effects.delay):
        audio = audio.expand(2, -1) * 0.5**0.5
        audio = audio.clone()
    if effects.chorus:
        audio = _chorused(audio, effects.chorus, rate)
    for kind, curve in effects.filter:
        audio = _swept(audio, kind, curve, rate)
    for curve in effects.volume:
        audio = apply_curve(audio, curve, rate)
    if effects.width != 1 and audio.dim() == 2:
        middle, side = (audio[0] + audio[1]) / 2, (audio[0] - audio[1]) / 2 * effects.width
        audio = torch.stack([middle + side, middle - side])
    if effects.delay:
        audio = _echoed(audio, *effects.delay, rate)
    for curve in effects.duck:
        audio = apply_curve(audio, curve, rate)
    return audio
