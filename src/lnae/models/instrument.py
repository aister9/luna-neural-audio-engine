"""Learned instruments: note controls in, audio out.

`NeuralInstrument` is the contract for all three research methods. Only method C is
implemented. Method A (direct waveform regression) and method B (spectral coefficients
with inverse STFT) would be further subclasses that implement `forward`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from lnae.datasets.synthetic import NoteSegment
from lnae.dsp import SynthConfig, SynthParams, nyquist_mask, synthesize
from lnae.models import build_matched


class NeuralInstrument(nn.Module, ABC):
    @abstractmethod
    def forward(self, notes: NoteSegment, noise: Tensor) -> Tensor:
        """Render [B, (F - 1) * hop] samples. `noise` is white and has the same shape."""


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "fourier_kan"
    width: int = 64  # FourierKAN width; baselines are resized to match its parameter count
    hidden_layers: int = 3
    order: int = 16
    pitch_range: tuple[float, float] = (48.0, 83.0)
    max_time: float = 4.0
    max_release: float = 0.4
    init_decay: float = 1.0  # FourierKAN only
    omega: float = 30.0  # SIREN only
    # Seconds. If positive, time enters as log(1 + t / time_warp), which gives the first
    # milliseconds of a note far more of the input range. 0 keeps time linear.
    time_warp: float = 0.0
    n_extra: int = 0  # further inputs from 0 to 1, such as the share of each vowel


def exp_sigmoid(x: Tensor) -> Tensor:
    """Positive amplitude in (1e-7, 2), roughly exponential for small x (from DDSP)."""
    return 2 * torch.sigmoid(x) ** math.log(10) + 1e-7


class HarmonicNoiseInstrument(NeuralInstrument):
    """Method C: a control-rate network driving the differentiable DSP engine."""

    def __init__(self, config: ModelConfig, synth: SynthConfig, seed: int) -> None:
        super().__init__()
        self.config, self.synth = config, synth
        latest = config.max_time
        if config.time_warp > 0:
            latest = math.log1p(latest / config.time_warp)
        ranges = [(0.0, latest), config.pitch_range, (0.0, 127.0), (0.0, config.max_release)]
        ranges += [(0.0, 1.0)] * config.n_extra
        n_outputs = synth.n_harmonics + synth.n_noise_bands + 1
        self.network = build_matched(
            config.kind, ranges, n_outputs, config.width, config.hidden_layers, config.order, seed,
            config.init_decay, config.omega,
        )
        # Set after training by `lnae.training.repair`: gain [pitch, noise band] in dB.
        self.register_buffer("noise_repair", None, persistent=False)
        self.motion: dict[str, Tensor] | None = None  # from `lnae.training.motion`, for `Performer`

    def predict(self, notes: NoteSegment) -> SynthParams:
        """Synthesis parameters. Pitch is known, so f0 is given rather than predicted."""
        controls = notes.controls(self.synth.control_rate, self.config.max_release)
        if self.config.time_warp > 0:
            time = torch.log1p(controls[..., :1] / self.config.time_warp)
            controls = torch.cat([time, controls[..., 1:]], dim=-1)
        raw = self.network(controls)
        harmonics, noise, envelope = raw.split([self.synth.n_harmonics, self.synth.n_noise_bands, 1], -1)
        noise = exp_sigmoid(noise - 4)
        if self.noise_repair is not None:
            pitch = notes.pitch.float().clamp(0, len(self.noise_repair) - 1)
            below = pitch.long().clamp_max(len(self.noise_repair) - 2)
            gain = torch.lerp(self.noise_repair[below], self.noise_repair[below + 1], (pitch - below)[:, None])
            noise = noise * 10 ** (gain[:, None] / 20)
        f0 = notes.f0()
        mask = nyquist_mask(f0, self.synth.n_harmonics, self.synth.sample_rate)
        # The offsets start training quiet instead of with 64 full-scale harmonics.
        return SynthParams(
            f0, exp_sigmoid(harmonics - 3) * mask, torch.sigmoid(envelope[..., 0]), noise
        )

    def render(self, params: SynthParams, notes: NoteSegment, noise: Tensor) -> Tensor:
        return synthesize(params, noise, self.synth, notes.initial_state(self.synth))[0]

    def forward(self, notes: NoteSegment, noise: Tensor) -> Tensor:
        return self.render(self.predict(notes), notes, noise)
