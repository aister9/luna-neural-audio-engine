import math
from pathlib import Path

import pytest
import torch

from lnae.audio.plots import plot_audio
from lnae.audio.wav import read_wav, write_wav
from lnae.dsp import (
    SynthConfig, SynthParams, accumulate_phase, additive_synth, adsr, filtered_noise,
    nyquist_mask, sine_oscillator, synthesize, upsample_control, waveform_amplitudes, white_noise,
)


def tone_amplitude(audio: torch.Tensor, freq: float, sr: int) -> float:
    """Amplitude at a frequency with a whole number of cycles in the signal."""
    t = torch.arange(audio.shape[-1], dtype=torch.float64) / sr
    basis = torch.exp(-2j * math.pi * freq * t)
    return float(2 * (audio.double().cpu() * basis).mean().abs())


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
@pytest.mark.parametrize("freq", [27.5, 440.0, 5000.0])
def test_frequency_accuracy_over_ten_seconds(device: str, sr: int, freq: float) -> None:
    n = 10 * sr
    audio, _ = sine_oscillator(torch.full((1, n), freq, device=device), 1.0, sr)
    expected = torch.sin(2 * math.pi * freq * torch.arange(n, dtype=torch.float64) / sr)
    # FP32 stores freq / sr with about 6e-8 relative rounding, i.e. a tiny constant detune.
    # Allow that (1e-7 relative, 0.0002 cents) plus 1e-4 cycles of accumulation error.
    allowed_cycles = 1e-7 * freq * 10 + 1e-4
    assert (audio[0].cpu().double() - expected).abs().max() < 2 * math.pi * allowed_cycles


def test_high_harmonic_does_not_drift(device: str) -> None:
    sr, n, f0 = 16000, 160000, 110.0
    amps = torch.zeros(1, n, 64, device=device)
    amps[..., 63] = 1
    audio, _ = additive_synth(torch.full((1, n), f0, device=device), amps, sr)
    expected = torch.sin(2 * math.pi * 64 * f0 * torch.arange(n, dtype=torch.float64) / sr)
    assert (audio[0].cpu().double() - expected).abs().max() < 0.05


@pytest.mark.parametrize("amplitude", [0.001, 0.25, 1.0])
def test_amplitude_accuracy(device: str, amplitude: float) -> None:
    audio, _ = sine_oscillator(torch.full((1, 16000), 440.0, device=device), amplitude, 16000)
    assert tone_amplitude(audio[0], 440, 16000) == pytest.approx(amplitude, rel=1e-3)


def test_additive_amplitudes_are_recovered(device: str) -> None:
    amps = torch.tensor([0.5, 0.3, 0.0, 0.1], device=device)
    f0 = torch.full((1, 16000), 200.0, device=device)
    audio, _ = additive_synth(f0, amps.expand(1, 16000, 4), 16000)
    for k, amp in enumerate(amps.tolist(), start=1):
        assert tone_amplitude(audio[0], 200 * k, 16000) == pytest.approx(amp, abs=1e-4)


@pytest.mark.parametrize("kind", ["sine", "sawtooth", "square", "triangle"])
def test_waveform_series_converges_to_shape(kind: str) -> None:
    n = 4000
    phase = torch.arange(n) / n
    k = torch.arange(1, 1001)
    built = (torch.sin(2 * math.pi * phase[:, None] * k) * waveform_amplitudes(kind, 1000)).sum(-1)
    ideal = {
        "sine": torch.sin(2 * math.pi * phase),
        "sawtooth": 2 * ((phase + 0.5) % 1) - 1,
        "square": torch.where(phase < 0.5, 1.0, -1.0),
        "triangle": 1 - 4 * ((phase - 0.25 + 0.5) % 1 - 0.5).abs(),
    }[kind]
    smooth = ((phase * 2) % 1 - 0.5).abs() < 0.4  # away from the jumps
    assert (built - ideal)[smooth].abs().max() < 0.01


def test_phase_is_continuous_across_uneven_blocks(device: str) -> None:
    sr, n = 16000, 16000
    t = torch.arange(n, device=device) / sr
    f0 = (300 + 40 * torch.sin(2 * math.pi * 5 * t)).unsqueeze(0)
    amps = torch.ones(1, n, 8, device=device) / 8
    whole, _ = additive_synth(f0, amps, sr)
    pieces, phase = [], None
    for start, end in [(0, 1), (1, 700), (700, 9001), (9001, n)]:
        block, phase = additive_synth(f0[:, start:end], amps[:, start:end], sr, phase)
        pieces.append(block)
    assert (torch.cat(pieces, dim=1) - whole).abs().max() < 1e-3


def make_params(config: SynthConfig, n_frames: int, device: str) -> SynthParams:
    g = torch.Generator().manual_seed(1)
    b = 3
    return SynthParams(
        f0=(150 + 300 * torch.rand(b, 1, generator=g)).expand(b, n_frames).to(device),
        harmonics=(torch.rand(b, n_frames, config.n_harmonics, generator=g) / 64).to(device),
        envelope=torch.rand(b, n_frames, generator=g).to(device),
        noise=(torch.rand(b, n_frames, config.n_noise_bands, generator=g) * 0.1).to(device),
    )


def test_full_synth_streams_seamlessly(device: str) -> None:
    config = SynthConfig()
    params = make_params(config, 101, device)
    noise = white_noise(3, 100 * config.hop, torch.Generator().manual_seed(2), device)
    whole, _ = synthesize(params, noise, config)
    pieces, state = [], None
    for a, b in [(0, 1), (1, 30), (30, 100)]:
        part = SynthParams(*(x[:, a : b + 1] for x in vars(params).values()))
        block, state = synthesize(part, noise[:, a * config.hop : b * config.hop], config, state)
        pieces.append(block)
    assert (torch.cat(pieces, dim=1) - whole).abs().max() < 1e-3


def test_gradients_reach_every_continuous_parameter(device: str) -> None:
    config = SynthConfig()
    params = make_params(config, 26, device)
    leaves = [x.detach().clone().requires_grad_() for x in vars(params).values()]
    noise = white_noise(3, 25 * config.hop, torch.Generator().manual_seed(2), device)
    synthesize(SynthParams(*leaves), noise, config)[0].square().mean().backward()
    for leaf in leaves:
        assert leaf.grad is not None and leaf.grad.isfinite().all() and leaf.grad.abs().sum() > 0


def test_frequency_gradient_matches_analytic() -> None:
    sr, n = 16000, 400
    f = torch.tensor(200.0, requires_grad=True)
    audio, _ = sine_oscillator(f.expand(1, n), 1.0, sr)
    audio[0, -1].backward()
    t = (n - 1) / sr
    assert f.grad.item() == pytest.approx(2 * math.pi * t * math.cos(2 * math.pi * 200 * t), rel=1e-3)


def test_adsr_values_gradients_and_segments() -> None:
    p = [torch.tensor([v], requires_grad=True) for v in (0.1, 0.2, 0.5, 0.4, 1.0)]
    times = torch.tensor([0.0, 0.05, 0.1, 0.2, 0.3, 0.9, 1.2, 1.4, 2.0])
    env = adsr(times, *p)
    expected = torch.tensor([[0, 0.5, 1, 0.75, 0.5, 0.5, 0.25, 0, 0]])
    assert torch.allclose(env, expected, atol=1e-5)
    env.sum().backward()
    assert all(x.grad is not None and x.grad.abs() > 0 for x in p)
    # A segment evaluated on its own equals the same slice of the whole note.
    assert torch.equal(adsr(times[4:], *p), env[:, 4:])


def test_adsr_release_during_attack_has_no_jump() -> None:
    one = torch.ones(1)
    env = adsr(torch.linspace(0, 1, 1001), one * 0.5, one * 0.1, one * 0.5, one * 0.2, one * 0.25)
    assert env.max() == pytest.approx(0.5, abs=1e-3)
    assert env.diff().abs().max() < 0.01


def test_upsample_is_linear_and_hits_frames() -> None:
    frames = torch.tensor([[0.0, 1.0, 0.0]])
    assert torch.allclose(upsample_control(frames, 4), torch.tensor([[0, 0.25, 0.5, 0.75, 1, 0.75, 0.5, 0.25]]))


@pytest.mark.parametrize("sr", [16000, 48000])
def test_no_energy_from_harmonics_above_nyquist(device: str, sr: int) -> None:
    f0 = sr / 16 * 1.1  # only harmonics 1..7 fit; 8 and up would fold back
    amps = torch.ones(1, sr, 40, device=device)
    f0_t = torch.full((1, sr), f0, device=device)
    assert nyquist_mask(f0_t[0, 0], 40, sr).sum() == 7
    audio, _ = additive_synth(f0_t, amps, sr)
    in_band, _ = additive_synth(f0_t, amps[..., :7], sr)
    assert torch.allclose(audio, in_band, atol=1e-5)
    alias = sr - 9 * f0
    assert tone_amplitude(audio[0], alias, sr) < 1e-3
    # Prove the check can fail: an unmasked 9th harmonic does land on that alias.
    raw = torch.sin(2 * math.pi * 9 * f0 * torch.arange(sr, dtype=torch.float64) / sr)
    assert tone_amplitude(raw, alias, sr) > 0.9


def test_sine_at_or_above_nyquist_is_silent() -> None:
    assert sine_oscillator(torch.full((1, 100), 8000.0), 1.0, 16000)[0].abs().max() == 0


def test_white_noise_is_flat_and_reproducible() -> None:
    a = white_noise(1, 1 << 17, torch.Generator().manual_seed(3))
    b = white_noise(1, 1 << 17, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    assert a.mean().abs() < 0.01 and a.std().item() == pytest.approx(3**-0.5, rel=0.01)
    bands = torch.fft.rfft(a[0])[1:].abs().square()[:65536].reshape(8, -1).mean(1)
    assert bands.max() / bands.min() < 1.1


def test_filtered_noise_follows_response(device: str) -> None:
    noise = white_noise(1, 64 * 2000, torch.Generator().manual_seed(4), device)
    flat, _ = filtered_noise(noise, torch.ones(1, 2000, 33, device=device))
    assert torch.allclose(flat[:, 32:], noise[:, :-32], atol=1e-5)  # unity gain, known delay
    low = torch.zeros(1, 2000, 33, device=device)
    low[..., :9] = 1  # pass 0-2 kHz of 8 kHz
    power = torch.fft.rfft(filtered_noise(noise, low)[0][0]).abs().square()
    n = len(power)
    assert power[n * 3 // 8 :].mean() < 1e-3 * power[: n // 5].mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_gpu_consistency() -> None:
    config = SynthConfig()
    outputs = []
    for device in ("cpu", "cuda"):
        noise = white_noise(3, 250 * config.hop, torch.Generator().manual_seed(5), device)
        outputs.append(synthesize(make_params(config, 251, device), noise, config)[0].cpu())
    assert (outputs[0] - outputs[1]).abs().max() < 1e-3


def test_batch_items_are_independent_and_unnormalised() -> None:
    config = SynthConfig()
    params = make_params(config, 11, "cpu")
    noise = white_noise(3, 10 * config.hop, torch.Generator().manual_seed(6))
    full, _ = synthesize(params, noise, config)
    one, _ = synthesize(SynthParams(*(x[1:2] for x in vars(params).values())), noise[1:2], config)
    assert torch.allclose(full[1:2], one, atol=1e-5)
    params.envelope = params.envelope * 0.5
    assert torch.allclose(synthesize(params, noise, config)[0], full * 0.5, atol=1e-5)


def test_phase_requires_fp32_and_rates_must_divide() -> None:
    with pytest.raises(TypeError):
        accumulate_phase(torch.ones(1, 4, dtype=torch.float16), 16000)
    with pytest.raises(ValueError, match="multiple"):
        SynthConfig(sample_rate=44100, control_rate=250)


def test_wav_round_trip_clipping_and_plot(tmp_path: Path) -> None:
    audio = 0.3 * torch.sin(torch.arange(8000) * 0.1)
    assert write_wav(tmp_path / "a.wav", audio, 22050) == 0
    loaded, sr = read_wav(tmp_path / "a.wav")
    assert sr == 22050 and (loaded - audio).abs().max() < 2e-5  # level kept, not normalised
    with pytest.warns(UserWarning, match="clipped"):
        assert write_wav(tmp_path / "b.wav", torch.tensor([0.0, 1.5]), 16000) == 1
    plot_audio(tmp_path / "p.png", {"a": audio}, 22050)
    assert (tmp_path / "p.png").stat().st_size > 1000
