"""The common synthesis interface: control-rate parameters in, waveform out."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from lnae.dsp.envelope import upsample_control
from lnae.dsp.noise import filtered_noise
from lnae.dsp.oscillator import additive_synth


@dataclass(frozen=True)
class SynthConfig:
    sample_rate: int = 16000
    control_rate: int = 250
    n_harmonics: int = 64
    n_noise_bands: int = 33

    def __post_init__(self) -> None:
        if self.sample_rate % self.control_rate:
            raise ValueError(
                f"sample_rate {self.sample_rate} must be a multiple of control_rate "
                f"{self.control_rate} (for 44100 Hz use e.g. 252 or 300)"
            )

    @property
    def hop(self) -> int:
        return self.sample_rate // self.control_rate


@dataclass
class SynthParams:
    """Everything any instrument model must predict. All tensors have F control frames."""

    f0: Tensor  # [B, F] Hz
    harmonics: Tensor  # [B, F, K] linear amplitude before the envelope
    envelope: Tensor  # [B, F] gain applied to harmonics and noise
    noise: Tensor  # [B, F, M] filter magnitudes before the envelope


@dataclass
class SynthState:
    """Carried between consecutive blocks of the same notes."""

    phase: Tensor  # [B] cycles
    noise_tail: Tensor | None = None


def synthesize(
    params: SynthParams, noise: Tensor, config: SynthConfig, state: SynthState | None = None
) -> tuple[Tensor, SynthState]:
    """Render (F - 1) * hop samples [B, T]. Output level is never normalised."""
    gain = params.envelope.unsqueeze(-1)
    harmonic, phase = additive_synth(
        upsample_control(params.f0, config.hop),
        upsample_control(params.harmonics * gain, config.hop),
        config.sample_rate,
        state.phase if state else None,
    )
    noisy, tail = filtered_noise(
        noise, (params.noise * gain)[:, :-1], state.noise_tail if state else None
    )
    return harmonic + noisy, SynthState(phase, tail)


def swap_noise(audio: Tensor, params: SynthParams, old: Tensor, new: Tensor) -> Tensor:
    """`audio`, rendered with noise `old`, as if rendered with `new`; oscillators are reused.

    Exact because noise filtering is linear. For renders that began without a noise tail.
    """
    magnitudes = (params.noise * params.envelope.unsqueeze(-1))[:, :-1]
    return audio + filtered_noise(new - old, magnitudes)[0]
