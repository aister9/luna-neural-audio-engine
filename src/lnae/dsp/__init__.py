"""Differentiable DSP engine. Contains no neural network code."""

from lnae.dsp.envelope import adsr, upsample_control
from lnae.dsp.noise import filtered_noise, white_noise
from lnae.dsp.oscillator import (
    accumulate_phase,
    additive_synth,
    nyquist_mask,
    sine_oscillator,
    waveform_amplitudes,
)
from lnae.dsp.synthesis import SynthConfig, SynthParams, SynthState, swap_noise, synthesize

__all__ = [
    "SynthConfig",
    "SynthParams",
    "SynthState",
    "accumulate_phase",
    "additive_synth",
    "adsr",
    "filtered_noise",
    "nyquist_mask",
    "sine_oscillator",
    "swap_noise",
    "synthesize",
    "upsample_control",
    "waveform_amplitudes",
    "white_noise",
]
