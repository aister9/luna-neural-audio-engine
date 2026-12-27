"""Differentiable DSP engine. Contains no neural network code."""

from lnae.dsp.drums import DRUMS, drum_hit
from lnae.dsp.envelope import adsr, upsample_control
from lnae.dsp.mixing import Channel, Mixer, master, mix_down
from lnae.dsp.noise import band_pass, filtered_noise, white_noise
from lnae.dsp.oscillator import (
    accumulate_phase,
    additive_synth,
    nyquist_mask,
    sine_oscillator,
    waveform_amplitudes,
)
from lnae.dsp.synthesis import SynthConfig, SynthParams, SynthState, swap_noise, synthesize

__all__ = [
    "DRUMS",
    "Channel",
    "Mixer",
    "SynthConfig",
    "SynthParams",
    "SynthState",
    "accumulate_phase",
    "additive_synth",
    "adsr",
    "band_pass",
    "drum_hit",
    "filtered_noise",
    "master",
    "mix_down",
    "nyquist_mask",
    "sine_oscillator",
    "swap_noise",
    "synthesize",
    "upsample_control",
    "waveform_amplitudes",
    "white_noise",
]
