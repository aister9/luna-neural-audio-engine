"""Stereo placement, reverb and mastering. Plain signal processing, nothing learned."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from lnae.dsp.noise import band_pass, white_noise


@dataclass
class Channel:
    """One dry voice of a mix."""

    audio: Tensor  # [T], or [2, T] if it is stereo already
    pan: float = 0.0  # -1 left, 0 centre, 1 right
    reverb: float = 0.2  # level of the reverb relative to the dry sound
    low_cut: float = 0.0  # Hz; removes what only muddies the bass


def pan(audio: Tensor, position: float) -> Tensor:
    """[T] -> [2, T] at constant power; [2, T] is turned down on the far side instead."""
    if audio.dim() == 2:
        return audio * torch.tensor([[min(1.0, 1 - position)], [min(1.0, 1 + position)]])
    angle = (position + 1) * math.pi / 4
    return torch.stack([audio * math.cos(angle), audio * math.sin(angle)])


def resample(audio: Tensor, old: int, new: int) -> Tensor:
    """Band-limited change of sample rate along the last axis, in stretches of about 10 s."""
    if old == new or audio.shape[-1] == 0:
        return audio
    common = math.gcd(old, new)
    unit, finer = old // common, new // common
    edge = -(-old // 2 // unit) * unit  # half a second on both sides that fades and is thrown away
    step = 20 * edge
    length = audio.shape[-1]
    result = audio.new_zeros(*audio.shape[:-1], round(length * new / old))
    fade = torch.sin(torch.linspace(0, math.pi / 2, edge // 2)) ** 2
    window = torch.cat([fade, torch.ones(step + 2 * edge - 2 * len(fade)), fade.flip(0)])
    for start in range(0, length, step):
        begin, end = start - edge, start + step + edge
        piece = torch.nn.functional.pad(audio[..., max(0, begin) : end], (max(0, -begin), max(0, end - length)))
        spectrum = torch.fft.rfft(piece * window)
        size = piece.shape[-1] // unit * finer
        fine = torch.fft.irfft(spectrum[..., : size // 2 + 1], size) * (new / old)
        to = start // unit * finer
        fine = fine[..., edge // unit * finer :][..., : min(step // unit * finer, result.shape[-1] - to)]
        result[..., to : to + fine.shape[-1]] = fine
    return result


def room_response(seconds: float, rate: int, seed: int = 0) -> Tensor:
    """Impulse response [2, T] of a room with the given decay time (60 dB), of unit energy per side.

    A few early reflections, then noise that dies away faster at high frequencies. The sides
    are independent, which is what makes a room sound wide.
    """
    generator = torch.Generator().manual_seed(seed)
    time = torch.arange(round(seconds * rate)) / rate
    delay = round(0.018 * rate)
    noise = white_noise(2, len(time), generator)
    tail = torch.zeros_like(noise)
    for low, high, share in ((200, 900, 1.0), (900, 3500, 0.8), (3500, 0.45 * rate, 0.45)):
        band = torch.stack([band_pass(side, low, high, rate) for side in noise])
        tail += band * torch.exp(-6.9 * time / (share * seconds))
    response = torch.nn.functional.pad(tail, (delay, 0))
    loudest = tail.abs().max()
    for side in range(2):
        at = ((0.007 + 0.045 * torch.rand(6, generator=generator)) * rate).long()
        level = loudest * 1.5 * torch.exp(-at / (0.03 * rate))
        response[side].index_add_(0, at, level * torch.sign(torch.rand(6, generator=generator) - 0.5))
    return response / response.square().sum(1, keepdim=True).sqrt()


def _convolved(audio: Tensor, kernel: Tensor) -> Iterator[tuple[int, Tensor]]:
    """Linear convolution in pieces: (first sample, samples) of overlapping stretches that add up to it."""
    size = 2 ** math.ceil(math.log2(2 * kernel.shape[-1]))
    step = size - kernel.shape[-1] + 1
    spectrum = torch.fft.rfft(kernel, size)
    for start in range(0, audio.shape[-1], step):
        block = audio[..., start : start + step]
        yield start, torch.fft.irfft(torch.fft.rfft(block, size) * spectrum, size)[..., : block.shape[-1] + kernel.shape[-1] - 1]


def _low_cut(frequency: float, rate: int) -> tuple[Tensor, int]:
    """Zero-phase filter that removes what is below `frequency`, and the sample at its middle."""
    middle = round(20 / frequency * rate)  # its ringing has died away by then
    impulse = torch.zeros(2 * middle + 1)
    impulse[middle] = 1
    return band_pass(impulse, frequency, rate, rate), middle


class Mixer:
    """Sums channels in stereo with one shared reverb. A channel can be thrown away once it is added."""

    def __init__(self, rate: int, room: float = 1.4, length: int = 0) -> None:
        self.rate, self.room = rate, room
        self.dry, self.send = torch.zeros(2, length), torch.zeros(2, length)

    def _put(self, start: int, audio: Tensor, channel: Channel, length: int) -> None:
        audio, start = audio[..., max(0, -start) :], max(0, start)
        placed = pan(audio[..., : max(0, length - start)], channel.pan)
        self.dry[:, start : start + placed.shape[1]] += placed
        self.send[:, start : start + placed.shape[1]] += channel.reverb * placed

    def add(self, channel: Channel) -> None:
        length = channel.audio.shape[-1]
        if length > self.dry.shape[1]:
            self.dry, self.send = (torch.nn.functional.pad(x, (0, length - x.shape[1])) for x in (self.dry, self.send))
        if channel.low_cut > 0:
            kernel, middle = _low_cut(channel.low_cut, self.rate)
            for start, piece in _convolved(channel.audio, kernel):
                self._put(start - middle, piece, channel, length)
        else:
            for start in range(0, length, 2**17):
                self._put(start, channel.audio[..., start : start + 2**17], channel, length)

    def result(self) -> Tensor:
        """[2, T] with the tail of the room. Ends the mixer."""
        dry, send = self.dry, self.send
        del self.dry, self.send
        if not send.any():
            return dry
        # The room without its bass, instead of a second filtered copy of the song.
        middle = round(0.1 * self.rate)
        room = band_pass(torch.nn.functional.pad(room_response(self.room, self.rate), (middle, middle)), 220, self.rate, self.rate)
        length = dry.shape[1] + room.shape[1] - 2 * middle - 1
        wet = torch.nn.functional.pad(dry, (0, length - dry.shape[1]))
        del dry
        for start, piece in _convolved(send, room):
            start -= middle
            piece = piece[:, max(0, -start) :][:, : length - max(0, start)]
            wet[:, max(0, start) : max(0, start) + piece.shape[1]] += piece
        return wet


def mix_down(channels: list[Channel], rate: int, room: float = 1.4, length: int = 0) -> Tensor:
    """Sum the channels in stereo with one shared reverb: [2, T], at least `length` plus its tail."""
    mixer = Mixer(rate, room, max([length, *(c.audio.shape[-1] for c in channels)]))
    for channel in channels:
        mixer.add(channel)
    return mixer.result()


def loudness(audio: Tensor, rate: int, window: float = 3.0) -> float:
    """RMS in dB of the loudest `window` seconds of [2, T], found in steps of 10 ms."""
    step = max(1, rate // 100)
    count = -(-audio.shape[1] // step)
    if count == 0:
        return -120.0
    power = torch.stack([piece.square().sum().double() / 2 for piece in audio.split(step, 1)])
    size = min(count, round(window * rate / step))
    total = torch.nn.functional.pad(power.cumsum(0), (1, 0))
    return 10 * math.log10(float((total[size:] - total[:-size]).max()) / min(audio.shape[1], size * step) + 1e-12)


def lufs(audio: Tensor, rate: int) -> float:
    """Integrated loudness of [2, T] after ITU-R BS.1770: K-weighted, quiet stretches left out."""
    if audio.shape[1] < round(0.4 * rate):
        audio = torch.nn.functional.pad(audio, (0, round(0.4 * rate) - audio.shape[1]))
    block = round(0.4 * rate)
    hop, ring = block // 4, rate  # each stretch starts 1 s early, so that the filters have settled
    step = 100 * hop
    size = ring + step
    z = torch.exp(-2j * math.pi * torch.arange((size + rate // 10) // 2 + 1, dtype=torch.float64) / (size + rate // 10))

    def biquad(b: tuple[float, ...], a: tuple[float, ...]) -> Tensor:
        return (b[0] + b[1] * z + b[2] * z**2) / (1 + a[0] * z + a[1] * z**2)

    def section(frequency: float, q: float, db: float | None) -> Tensor:
        k = math.tan(math.pi * frequency / rate)
        a0 = 1 + k / q + k * k
        a = (2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0)
        if db is None:
            return biquad((1.0, -2.0, 1.0), a)
        high = 10 ** (db / 20)
        band = high**0.4996667741545416
        return biquad(((high + band * k / q + k * k) / a0, 2 * (k * k - high) / a0,
                       (high - band * k / q + k * k) / a0), a)

    weight = section(1681.974450955533, 0.7071752369554196, 3.999843853973347)
    weight = weight * section(38.13547087602444, 0.5003270373238773, None)
    hops = []  # energy of every 0.1 s
    for start in range(0, audio.shape[1] // hop * hop, step):
        piece = audio[:, max(0, start - ring) : min(start + step, audio.shape[1] // hop * hop)].double()
        early = min(start, ring)
        heard = torch.fft.irfft(torch.fft.rfft(piece, size + rate // 10) * weight, size + rate // 10)
        hops.append(heard[:, early : piece.shape[1]].square().sum(0).view(-1, hop).sum(1))
    power = torch.cat(hops).unfold(0, 4, 1).sum(1) / block
    level = -0.691 + 10 * torch.log10(power.clamp_min(1e-15))
    kept = level > -70
    if not kept.any():
        return -120.0
    kept &= level > -0.691 + 10 * torch.log10(power[kept].mean()) - 10
    return float(-0.691 + 10 * torch.log10(power[kept].mean()))


def _true_peaks(audio: Tensor, block: int) -> Tensor:
    """The highest level in every `block` samples of [2, T], also between the samples, which players and MP3 encoders restore."""
    length, edge, step = audio.shape[1], 512, 100 * block
    ramp = torch.linspace(0, 1, edge // 2)
    size = step + 2 * edge
    window = torch.ones(size)
    window[: edge // 2], window[-(edge // 2) :] = ramp, ramp.flip(0)
    peaks = []
    for start in range(0, length, step):
        begin = start - edge
        piece = audio[:, max(0, begin) : start + step + edge]
        left = max(0, -begin)
        piece = torch.nn.functional.pad(piece, (left, size - left - piece.shape[1])) * window
        fine = 4 * torch.fft.irfft(torch.fft.rfft(piece), 4 * size)
        peaks.append(fine[:, 4 * edge : 4 * (edge + step)].abs().amax(0).view(-1, 4 * block).amax(1))
    return torch.cat(peaks)[: math.ceil(length / block)]


def limit(audio: Tensor, rate: int, ceiling: float = 0.89) -> tuple[Tensor, float]:
    """Turn down only the peaks above `ceiling`, both sides alike. Also returns the largest cut in dB."""
    gain, cut = limiter_gain(audio, rate, ceiling)
    return audio * gain, cut


def limiter_gain(audio: Tensor, rate: int, ceiling: float = 0.89) -> tuple[Tensor, float]:
    """The limiter's gain for every sample of [2, T], and the largest cut in dB.

    The gain falls smoothly over 20 ms before a peak and recovers in the same time after it.
    """
    block, reach = max(1, rate // 1000), 20
    count = math.ceil(audio.shape[1] / block)
    if count == 0:
        return audio.new_ones(0), 0.0
    peaks = _true_peaks(audio, block)
    need = (ceiling / peaks.clamp_min(1e-9)).clamp_max(1)
    # Lowest gain needed nearby, then a mean over a shorter span, so no peak can slip through.
    lowest = -torch.nn.functional.max_pool1d(-need[None, None], 2 * reach + 3, 1, reach + 1)
    edges = torch.nn.functional.pad(lowest, (reach, reach), mode="replicate") if count > 1 else (
        lowest.expand(1, 1, 2 * reach + 1))
    smooth = torch.nn.functional.avg_pool1d(edges, 2 * reach + 1, 1)
    gain = torch.nn.functional.interpolate(smooth, size=count * block, mode="linear", align_corners=False)
    return gain[0, 0, : audio.shape[1]], float(-20 * need.min().log10())


def master(audio: Tensor, rate: int, target: float = -14.0, overwrite: bool = False) -> tuple[Tensor, float, float]:
    """One gain for the whole song, then the limiter.

    Brings the loudest 3 s to `target` dB RMS, so songs match each other while the balance of
    notes, voices and sections stays as written. Returns audio, gain in dB and the largest cut in dB.
    `overwrite` reuses the memory of `audio`.
    """
    level = loudness(audio, rate)
    if level < -90:
        return audio, 0.0, 0.0
    gain = target - level
    change = 10 ** (gain / 20)
    audio = audio.mul_(change) if overwrite else audio * change
    curve, cut = limiter_gain(audio, rate)
    audio *= curve
    return audio, gain, cut


def master_gain(audio: Tensor, rate: int, target: float) -> Tensor:
    """Gain for every sample that brings the whole to `target` LUFS and keeps its peaks under the ceiling."""
    level = lufs(audio, rate)
    if level < -90:
        return audio.new_ones(audio.shape[1])
    gain = 10 ** ((target - level) / 20)
    return gain * limiter_gain(audio * gain, rate)[0]
