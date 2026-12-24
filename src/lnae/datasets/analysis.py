"""Estimate synthesis parameters from a recorded note of roughly known pitch."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from lnae.dsp import SynthConfig

STEPS_PER_OCTAVE = 600  # pitch grid of `analyse_moving`, 2 cents


@dataclass
class NoteAnalysis:
    """Control-rate estimates with F = samples / hop + 1 frames."""

    f0: float  # Hz, energy-weighted mean over the note
    track: Tensor  # [F] pitch in Hz, smoothed over about 60 ms; f0 where the note is silent
    wobble_cents: float  # energy-weighted standard deviation of the unsmoothed pitch around f0
    amplitudes: Tensor  # [F, K] harmonic amplitudes including the envelope
    reliable: Tensor  # [F, K] bool: the harmonic stands clear of the noise around it
    noise: Tensor  # [F, M] noise-filter magnitudes including the envelope


def _frames(audio: Tensor, size: int, hop: int) -> Tensor:
    """Frames [F, size] centred on the control-frame instants; silence outside the note."""
    padded = torch.nn.functional.pad(audio, (size // 2, size - size // 2))
    return padded.unfold(0, size, hop)[: len(audio) // hop + 1]


def _fit_harmonics(audio: Tensor, f0: float, synth: SynthConfig, periods: float) -> tuple[Tensor, Tensor]:
    """Windowed least-squares fit of all harmonics below Nyquist, solved once per note.

    Returns complex amplitudes [F, K] with the phase of a steady tone at f0 removed, and the
    power each one picks up from white noise of unit variance [K].
    """
    count = min(synth.n_harmonics, math.ceil(synth.sample_rate / 2 / f0) - 1)
    size = 2 * round(max(periods * synth.sample_rate / f0, 0.012 * synth.sample_rate) / 2)
    time = (torch.arange(size, dtype=torch.float64, device=audio.device) - size // 2) / synth.sample_rate
    k = torch.arange(1, count + 1, dtype=torch.float64, device=audio.device)
    angle = 2 * math.pi * f0 * time[:, None] * k
    basis = torch.cat([angle.cos(), angle.sin()], dim=1)
    window = torch.hann_window(size, dtype=torch.float64, device=audio.device)[:, None]
    solver = torch.linalg.pinv(basis * window) * window.T
    a, b = (_frames(audio.double(), size, synth.hop) @ solver.T).chunk(2, dim=1)
    centre = torch.arange(len(a), dtype=torch.float64, device=audio.device) * synth.hop / synth.sample_rate
    steady = torch.polar(torch.ones(()).double().to(audio.device), -2 * math.pi * f0 * centre[:, None] * k)
    picked_up = solver.square().sum(1)
    return torch.complex(a, -b) * steady, picked_up[:count] + picked_up[count:]


def _pitch_deviation(fit: Tensor, synth: SynthConfig) -> tuple[Tensor, Tensor]:
    """Deviation from the assumed f0 in Hz for each frame step, and its weight."""
    k = torch.arange(1, fit.shape[1] + 1, device=fit.device)[:12]
    step = fit[1:, :12] * fit[:-1, :12].conj()
    weight = step.abs() * k**2
    each = step.angle() / (2 * math.pi * k * synth.hop / synth.sample_rate)
    total = weight.sum(1)
    return (each * weight).sum(1) / total.clamp_min(1e-20), total


def _noise_bands(audio: Tensor, f0: float, synth: SynthConfig) -> Tensor:
    """Noise magnitudes [F, M] from the spectrum between the harmonics."""
    size = 2 * round(max(8 * synth.sample_rate / f0, 512) / 2)
    window = torch.hann_window(size, dtype=torch.float64, device=audio.device)
    power = torch.fft.rfft(_frames(audio.double(), size, synth.hop) * window).abs().square()
    frequency = torch.arange(power.shape[1], device=audio.device) * synth.sample_rate / size
    nearest = (frequency / f0).round().clamp_min(0) * f0
    between = (frequency - nearest).abs() > 2.9 * synth.sample_rate / size
    spacing = synth.sample_rate / 2 / (synth.n_noise_bands - 1)
    centres = torch.arange(synth.n_noise_bands, device=audio.device) * spacing
    weight = (1 - (frequency[:, None] - centres).abs() / spacing).clamp_min(0) * between[:, None]
    density = power @ weight.double() / (weight.sum(0).clamp_min(1e-9) * window.square().sum())
    return (3 * density).sqrt()  # uniform noise in [-1, 1) has variance 1/3


def analyse_note(audio: Tensor, f0: float, synth: SynthConfig, periods: float = 3.0) -> NoteAnalysis:
    """Analyse one note [T]. `f0` may be a few percent off; the estimate is refined."""
    for _ in range(3):
        fit, _ = _fit_harmonics(audio, f0, synth, periods)
        deviation, weight = _pitch_deviation(fit, synth)
        f0 += float((deviation * weight).sum() / weight.sum())
    fit, picked_up = _fit_harmonics(audio, f0, synth, periods)
    deviation, weight = _pitch_deviation(fit, synth)
    cents = 1200 * torch.log2((1 + deviation / f0).clamp(0.5, 2))
    mean = (cents * weight).sum() / weight.sum()
    wobble = ((cents - mean).square() * weight).sum() / weight.sum()

    # Average numerator and denominator separately, so quiet frames follow loud neighbours.
    kernel = torch.hann_window(2 * round(0.06 * synth.control_rate) + 1, periodic=False,
                               dtype=torch.float64, device=audio.device)[None, None]
    prior = 1e-4 * weight.max()  # pulls silence towards f0

    def smooth(x: Tensor) -> Tensor:
        return torch.nn.functional.conv1d(x[None, None], kernel, padding=kernel.shape[-1] // 2)[0, 0]

    steps = f0 + smooth(deviation.clamp(-0.06 * f0, 0.06 * f0) * weight) / (smooth(weight) + prior)
    track = torch.cat([steps[:1], (steps[1:] + steps[:-1]) / 2, steps[-1:]])  # steps -> fence posts

    noise = _noise_bands(audio, f0, synth)
    # Remove the power that the fit picks up from the noise around each harmonic.
    position = torch.arange(1, fit.shape[1] + 1, device=audio.device) * f0 / synth.sample_rate * 2
    band = (position * (synth.n_noise_bands - 1)).round().long()
    excess = noise[:, band].square() / 3 * picked_up
    power = fit.abs().square()
    padding = (0, synth.n_harmonics - fit.shape[1])
    amplitudes = torch.nn.functional.pad((power - excess).clamp_min(0).sqrt(), padding)
    reliable = torch.nn.functional.pad(power > 10 * excess, padding)
    return NoteAnalysis(f0, track.float(), float(wobble.sqrt()), amplitudes.float(), reliable, noise.float())


def track_pitch(audio: Tensor, synth: SynthConfig, low: float, high: float, seconds: float = 0.03) -> tuple[Tensor, Tensor]:
    """YIN: pitch [F] in Hz and how periodic each frame is, 0 (noise) to 1."""
    size, longest = round(seconds * synth.sample_rate), math.ceil(synth.sample_rate / low)
    frames = _frames(audio.float(), size + longest, synth.hop)
    n = 2 ** math.ceil(math.log2(size + 2 * longest))
    head = torch.fft.rfft(frames[:, :size], n)
    cross = torch.fft.irfft(torch.fft.rfft(frames, n) * head.conj(), n)[:, : longest + 1]
    energy = torch.nn.functional.pad(frames.double().square().cumsum(1), (1, 0))
    moving = energy[:, size : size + longest + 1] - energy[:, : longest + 1]
    difference = (moving[:, :1] + moving - 2 * cross.double()).clamp_min(0)
    lags = torch.arange(1, longest + 1, device=audio.device)
    normal = torch.ones_like(difference)
    normal[:, 1:] = difference[:, 1:] * lags / difference[:, 1:].cumsum(1).clamp_min(1e-12)
    normal[:, : int(synth.sample_rate / high)] = 1
    inside = normal[:, 1:-1]
    dip = (inside <= normal[:, :-2]) & (inside < normal[:, 2:]) & (inside < 0.15)
    first = torch.where(dip.any(1), dip.float().argmax(1), inside.argmin(1)) + 1
    a, b, c = (normal.gather(1, (first + d)[:, None])[:, 0] for d in (-1, 0, 1))
    shift = ((a - c) / (2 * (a - 2 * b + c)).clamp_min(1e-9)).clamp(-0.5, 0.5)
    return (synth.sample_rate / (first + shift)).float(), (1 - b).clamp(0, 1).float()


class MovingAnalyser:
    """Analyses sounds whose pitch moves, such as singing, given a rough pitch track.

    `analyse_note` fits one fundamental to the whole note. With vibrato, harmonic 50 then misses
    its partial by far. Here every frame has its own fundamental, on a grid of 2 cents, and the
    solver of each grid point is kept for later notes, up to `KEEP` bytes in all.
    """

    KEEP = 600_000_000  # solvers of low notes take megabytes each and would fill the GPU

    def __init__(self, synth: SynthConfig, periods: float = 3.0) -> None:
        self.synth, self.periods = synth, periods
        self._bytes = 0
        self._solvers: dict[int, tuple[Tensor, Tensor]] = {}

    def _solver(self, step: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if step not in self._solvers:
            f0, synth = 2 ** (step / STEPS_PER_OCTAVE), self.synth
            count = min(synth.n_harmonics, math.ceil(synth.sample_rate / 2 / f0) - 1)
            size = 2 * round(max(self.periods * synth.sample_rate / f0, 0.012 * synth.sample_rate) / 2)
            time = (torch.arange(size, dtype=torch.float64, device=device) - size // 2) / synth.sample_rate
            angle = 2 * math.pi * f0 * time[:, None] * torch.arange(1, count + 1, device=device)
            window = torch.hann_window(size, dtype=torch.float64, device=device)[:, None]
            basis = torch.cat([angle.cos(), angle.sin()], 1) * window
            # Normal equations: far faster than pinv, and well conditioned for three periods.
            solver = torch.linalg.solve(basis.T @ basis, basis.T * window.T)
            power = solver.square().sum(1)
            if self._bytes > self.KEEP:
                self._solvers.clear()
                self._bytes = 0
            self._solvers[step] = solver.float(), (power[:count] + power[count:]).float()
            self._bytes += 4 * solver.numel()
        return self._solvers[step]

    def _fit(self, audio: Tensor, track: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Complex amplitudes [F, K] at each frame's centre, noise pick-up [F, K], and the grid pitch."""
        steps = (track.log2() * STEPS_PER_OCTAVE).round().long()
        fit = torch.zeros(len(track), self.synth.n_harmonics, dtype=torch.complex64, device=audio.device)
        picked = torch.zeros(len(track), self.synth.n_harmonics, device=audio.device)
        for step in steps.unique().tolist():
            solver, power = self._solver(step, audio.device)
            rows = (steps == step).nonzero()[:, 0]
            size, count = solver.shape[1], len(power)
            at = rows[:, None] * self.synth.hop + torch.arange(size, device=audio.device)
            frames = torch.nn.functional.pad(audio, (size // 2, size))[at]
            a, b = (frames @ solver.T).chunk(2, 1)
            fit[rows, :count], picked[rows, :count] = torch.complex(a, -b), power
        return fit, picked, 2 ** (steps / STEPS_PER_OCTAVE)

    def _noise(self, audio: Tensor, track: Tensor) -> Tensor:
        """Noise magnitudes [F, M] from the spectrum between the harmonics.

        Vibrato would smear the upper harmonics over the gaps, so time is first bent until the
        pitch is constant. That moves the noise by no more than the vibrato does.
        """
        synth, f0 = self.synth, float(track.median())
        frame = torch.arange(len(audio), device=audio.device) / synth.hop
        left = frame.long().clamp_max(len(track) - 2)
        ratio = (track[left] + (track[left + 1] - track[left]) * (frame - left)).double() / f0
        bent = torch.cat([ratio.new_zeros(1), ratio.cumsum(0)])  # bent time of every sample
        length = int(bent[-1])
        even = torch.arange(length, device=audio.device, dtype=torch.float64)
        right = torch.searchsorted(bent, even, right=True).clamp(1, len(audio))
        source = right - 1 + (even - bent[right - 1]) / ratio[right - 1]
        spectrum = torch.fft.rfft(audio)  # four times finer, then linear: images stay below -50 dB at 8 kHz
        fine = torch.fft.irfft(spectrum, 4 * len(audio)) * 4
        place = source * 4
        whole = place.long().clamp(0, len(fine) - 2)
        flat = torch.lerp(fine[whole], fine[whole + 1], (place - whole).float())

        size = 2 * round(max(8 * synth.sample_rate / f0, 512) / 2)
        window = torch.hann_window(size, device=audio.device)
        centres = bent[(torch.arange(len(track), device=audio.device) * synth.hop).clamp_max(len(audio))].round().long()
        at = centres[:, None] + torch.arange(size, device=audio.device)
        padded = torch.nn.functional.pad(flat, (size // 2, size + synth.hop))
        power = torch.fft.rfft(padded[at.clamp_max(len(padded) - 1)] * window).abs().square()
        frequency = torch.arange(power.shape[1], device=audio.device) * synth.sample_rate / size
        nearest = (frequency / f0).round() * f0
        between = ((frequency - nearest).abs() > 2.9 * synth.sample_rate / size).float()
        spacing = synth.sample_rate / 2 / (synth.n_noise_bands - 1)
        bands = torch.arange(synth.n_noise_bands, device=audio.device) * spacing
        shape = (1 - (frequency[:, None] - bands).abs() / spacing).clamp_min(0) * between[:, None]
        density = power @ shape / (shape.sum(0).clamp_min(1e-6) * window.square().sum())
        return (3 * density).sqrt()

    def __call__(self, audio: Tensor, track: Tensor) -> NoteAnalysis:
        synth, k = self.synth, torch.arange(1, 13, device=audio.device)
        for _ in range(2):  # the phase advance between frames refines the pitch
            fit, _, grid = self._fit(audio, track)
            turn = 2 * math.pi * k * synth.hop / synth.sample_rate
            middle = (grid[1:] + grid[:-1]) / 2
            step = fit[1:, :12] * fit[:-1, :12].conj() * torch.polar(torch.ones_like(middle)[:, None], -turn * middle[:, None])
            weight = step.abs() * k**2
            total = weight.sum(1)
            deviation = (step.angle() / turn * weight).sum(1) / total.clamp_min(1e-20)
            deviation = deviation.clamp(-0.03 * middle, 0.03 * middle) * (total > 1e-6 * total.max())
            steps = middle + deviation
            track = torch.cat([steps[:1], (steps[1:] + steps[:-1]) / 2, steps[-1:]])
            kernel = torch.hann_window(9, periodic=False, device=audio.device)[None, None]  # 36 ms
            wide = torch.nn.functional.pad(track[None, None], (4, 4), mode="replicate")
            track = torch.nn.functional.conv1d(wide, kernel / kernel.sum())[0, 0]
        fit, picked, _ = self._fit(audio, track)
        noise = self._noise(audio, track)
        position = track[:, None] * torch.arange(1, synth.n_harmonics + 1, device=audio.device) / synth.sample_rate * 2
        band = (position * (synth.n_noise_bands - 1)).round().long().clamp_max(synth.n_noise_bands - 1)
        excess = noise.gather(1, band).square() / 3 * picked
        power = fit.abs().square()
        f0 = float(track.median())
        cents = 1200 * torch.log2(track / f0)
        return NoteAnalysis(f0, track, float(cents.std()), (power - excess).clamp_min(0).sqrt(),
                            (power > 10 * excess) & (picked > 0), noise)
