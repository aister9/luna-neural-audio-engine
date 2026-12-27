"""Stereo placement, reverb and mastering. Plain signal processing, nothing learned."""

from __future__ import annotations

import math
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
    """Band-limited change of sample rate along the last axis, for whole sounds."""
    if old == new or audio.shape[-1] == 0:
        return audio
    unit = old // math.gcd(old, new)
    length = -(-(audio.shape[-1] + old // 50) // unit) * unit  # silence keeps the end off the start
    spectrum = torch.fft.rfft(torch.nn.functional.pad(audio, (0, length - audio.shape[-1])))
    result = torch.fft.irfft(spectrum[..., : length * new // old // 2 + 1], length * new // old) * (new / old)
    return result[..., : round(audio.shape[-1] * new / old)]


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


def _convolve(audio: Tensor, response: Tensor) -> Tensor:
    """Full linear convolution [2, T] * [2, R] -> [2, T + R - 1]."""
    length = audio.shape[1] + response.shape[1] - 1
    size = 2 ** math.ceil(math.log2(length))
    return torch.fft.irfft(torch.fft.rfft(audio, size) * torch.fft.rfft(response, size), size)[:, :length]


def mix_down(channels: list[Channel], rate: int, room: float = 1.4, length: int = 0) -> Tensor:
    """Sum the channels in stereo with one shared reverb: [2, T], at least `length` plus its tail."""
    length = max([length, *(c.audio.shape[-1] for c in channels)])
    dry, send = torch.zeros(2, length), torch.zeros(2, length)
    for channel in channels:
        audio = channel.audio
        if channel.low_cut > 0 and audio.shape[-1]:
            audio = band_pass(audio, channel.low_cut, rate, rate)
        placed = pan(audio, channel.pan)
        dry[:, : placed.shape[1]] += placed
        send[:, : placed.shape[1]] += channel.reverb * placed
    if not send.any():
        return dry
    wet = _convolve(band_pass(send, 220, rate, rate), room_response(room, rate))
    wet[:, :length] += dry
    return wet


def loudness(audio: Tensor, rate: int, window: float = 3.0) -> float:
    """RMS in dB of the loudest `window` seconds of [2, T]."""
    power = audio.square().mean(0)
    size = min(len(power), round(window * rate))
    if size == 0:
        return -120.0
    total = torch.nn.functional.pad(power.double().cumsum(0), (1, 0))
    return 10 * math.log10(float((total[size:] - total[:-size]).max()) / size + 1e-12)


def lufs(audio: Tensor, rate: int) -> float:
    """Integrated loudness of [2, T] after ITU-R BS.1770: K-weighted, quiet stretches left out."""
    if audio.shape[1] < round(0.4 * rate):
        audio = torch.nn.functional.pad(audio, (0, round(0.4 * rate) - audio.shape[1]))
    size = audio.shape[1] + rate // 10  # room for the filters to ring out
    z = torch.exp(-2j * math.pi * torch.arange(size // 2 + 1, dtype=torch.float64) / size)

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
    heard = torch.fft.irfft(torch.fft.rfft(audio.double(), size) * weight, size)[:, : audio.shape[1]]
    block = round(0.4 * rate)
    total = torch.nn.functional.pad(heard.square().sum(0).cumsum(0), (1, 0))
    at = torch.arange(0, audio.shape[1] - block + 1, block // 4)
    power = (total[at + block] - total[at]) / block
    level = -0.691 + 10 * torch.log10(power.clamp_min(1e-15))
    kept = level > -70
    if not kept.any():
        return -120.0
    kept &= level > -0.691 + 10 * torch.log10(power[kept].mean()) - 10
    return float(-0.691 + 10 * torch.log10(power[kept].mean()))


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
    peaks = torch.nn.functional.pad(audio.abs().amax(0), (0, count * block - audio.shape[1]))
    need = (ceiling / peaks.view(count, block).amax(1).clamp_min(1e-9)).clamp_max(1)
    # Lowest gain needed nearby, then a mean over a shorter span, so no peak can slip through.
    lowest = -torch.nn.functional.max_pool1d(-need[None, None], 2 * reach + 3, 1, reach + 1)
    edges = torch.nn.functional.pad(lowest, (reach, reach), mode="replicate") if count > 1 else (
        lowest.expand(1, 1, 2 * reach + 1))
    smooth = torch.nn.functional.avg_pool1d(edges, 2 * reach + 1, 1)
    gain = torch.nn.functional.interpolate(smooth, size=count * block, mode="linear", align_corners=False)
    return gain[0, 0, : audio.shape[1]], float(-20 * need.min().log10())


def master(audio: Tensor, rate: int, target: float = -14.0) -> tuple[Tensor, float, float]:
    """One gain for the whole song, then the limiter.

    Brings the loudest 3 s to `target` dB RMS, so songs match each other while the balance of
    notes, voices and sections stays as written. Returns audio, gain in dB and the largest cut in dB.
    """
    level = loudness(audio, rate)
    if level < -90:
        return audio, 0.0, 0.0
    gain = target - level
    limited, cut = limit(audio * 10 ** (gain / 20), rate)
    return limited, gain, cut


def master_gain(audio: Tensor, rate: int, target: float) -> Tensor:
    """Gain for every sample that brings the whole to `target` LUFS and keeps its peaks under the ceiling."""
    level = lufs(audio, rate)
    if level < -90:
        return audio.new_ones(audio.shape[1])
    gain = 10 ** ((target - level) / 20)
    return gain * limiter_gain(audio * gain, rate)[0]
