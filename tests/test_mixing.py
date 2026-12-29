import math
from pathlib import Path

import pytest
import torch

from lnae.audio.wav import read_wav, write_wav
from lnae.dsp import Channel, band_pass, master, mix_down, white_noise
from lnae.dsp.mixing import limit, loudness, lufs, pan, resample, room_response

RATE = 16000


def tone(frequency: float, seconds: float = 1.0, level: float = 0.3) -> torch.Tensor:
    return level * torch.sin(2 * math.pi * frequency * torch.arange(round(seconds * RATE)) / RATE)


@pytest.mark.parametrize("position", [-1.0, -0.4, 0.0, 0.7, 1.0])
def test_panning_keeps_power_and_side(position: float) -> None:
    left, right = pan(tone(440), position).square().mean(1)
    assert float(left + right) == pytest.approx(float(tone(440).square().mean()), rel=1e-4)
    assert math.copysign(1, float(right - left)) == math.copysign(1, position) or abs(position) < 1e-6


def test_room_decays_by_60_db_in_its_time_and_is_wide() -> None:
    response = room_response(1.0, RATE)
    assert torch.allclose(response.square().sum(1), torch.ones(2))
    start, end = (response[:, a : a + 800].square().mean().sqrt() for a in (1000, 14000))
    # 13000 samples are 0.81 s: 49 dB for the slowest band, more for the others.
    assert 45 < 20 * math.log10(start / end) < 70
    assert abs(float((response[0] * response[1]).sum())) < 0.2


def test_dry_mix_is_the_plain_sum_and_reverb_adds_a_tail() -> None:
    a, b = tone(440), tone(660, 0.5)
    dry = mix_down([Channel(a, reverb=0), Channel(b, reverb=0)], RATE, length=20000)
    assert dry.shape == (2, 20000)
    assert torch.allclose(dry[0, :8000], (a[:8000] + b) * math.sqrt(0.5), atol=1e-6)
    wet = mix_down([Channel(a, reverb=0.3)], RATE, room=1.0)
    tail = wet[:, len(a) + 400 : len(a) + 4000]
    assert wet.shape[1] > len(a) + 15000 and tail.abs().max() > 1e-3
    assert wet[:, -400:].abs().max() < 1e-3


def test_low_cut_removes_only_the_bottom() -> None:
    low, high = (band_pass(tone(f), 100, RATE, RATE).square().mean().sqrt() / tone(f).square().mean().sqrt()
                 for f in (40, 400))
    assert low < 0.01 and high > 0.99


def test_limiter_never_passes_the_ceiling_and_leaves_quiet_sound_alone() -> None:
    quiet = 0.3 * white_noise(2, 40000, torch.Generator().manual_seed(0))
    same, cut = limit(quiet, RATE)
    assert cut == 0 and torch.equal(same, quiet)
    loud = quiet.clone()
    loud[:, [0, 7, 15999, 16000, 39999]] = 3.0
    limited, cut = limit(loud, RATE)
    assert limited.abs().max() <= 0.89 + 1e-5
    assert 20 * math.log10(3 / 0.89) < cut < 20 * math.log10(3 * 1.5 / 0.89)  # two neighbours at 3 peak higher in between
    assert torch.equal(limited[:, 8000:12000], loud[:, 8000:12000])  # far from any peak
    assert limit(torch.zeros(2, 0), RATE)[1] == 0


def test_master_reaches_the_target_and_keeps_section_balance() -> None:
    song = torch.cat([tone(440, 4, 0.02), tone(440, 4, 0.08)]).expand(2, -1)
    finished, gain, cut = master(song, RATE, target=-16)
    assert loudness(finished, RATE) == pytest.approx(-16, abs=0.05) and cut == 0
    soft, loud = finished[0, 8000:56000].square().mean().sqrt(), finished[0, 72000:120000].square().mean().sqrt()
    assert float(loud / soft) == pytest.approx(4, rel=1e-3)
    silence = torch.zeros(2, RATE)
    assert torch.equal(master(silence, RATE)[0], silence)


def test_stereo_wav_round_trip_and_datasets_still_refuse_it(tmp_path: Path) -> None:
    audio = torch.stack([tone(440), tone(330)])
    write_wav(tmp_path / "s.wav", audio, RATE)
    loaded, rate = read_wav(tmp_path / "s.wav", channels=2)
    assert rate == RATE and torch.allclose(loaded, audio, atol=1 / 32767)
    with pytest.raises(ValueError, match="expected 1-channel"):
        read_wav(tmp_path / "s.wav")


def test_resampling_keeps_pitch_level_and_length() -> None:
    time = torch.arange(16000 * 2, dtype=torch.float64) / 16000
    window = torch.hann_window(32000, periodic=False)
    finer = resample((torch.sin(2 * torch.pi * 3000 * time) * window).float(), 16000, 44100)
    time = torch.arange(44100 * 2, dtype=torch.float64) / 44100
    expected = torch.sin(2 * torch.pi * 3000 * time) * torch.sin(torch.pi * time / 2) ** 2
    assert len(finer) == 88200 and (finer - expected).abs().max() < 1e-4


def test_working_in_pieces_gives_the_sound_of_working_at_once() -> None:
    seconds, rate = 25, 44100  # several pieces of every kind
    audio = 0.1 * white_noise(1, seconds * rate, torch.Generator().manual_seed(1))[0]
    audio[: rate // 2] = audio[-rate // 2 :] = 0  # the old filters wrapped around
    cut = band_pass(audio, 40, rate, rate)
    placed = pan(cut, 0.3)
    room = room_response(1.4, rate)
    send = torch.nn.functional.pad(0.25 * placed, (0, 3 * rate))
    size = send.shape[1]
    expected = torch.fft.irfft(torch.fft.rfft(band_pass(send, 220, rate, rate)) * torch.fft.rfft(room, size), size)
    expected[:, : len(audio)] += placed
    mixed = mix_down([Channel(audio, 0.3, 0.25, 40)], rate)
    assert (mixed - expected[:, : mixed.shape[1]]).square().mean().sqrt() < 1e-3 * expected.square().mean().sqrt()

    slow = band_pass(0.1 * white_noise(1, 25 * 16000, torch.Generator().manual_seed(2))[0], 50, 6500, 16000)
    slow[:8000] = slow[-8000:] = 0
    whole = torch.fft.irfft(torch.fft.rfft(slow), 25 * 44100) * 44100 / 16000
    assert (resample(slow, 16000, 44100) - whole).square().mean().sqrt() < 1e-3 * whole.square().mean().sqrt()


def test_lufs_of_a_long_tone_matches_the_standard() -> None:
    long = (torch.sin(2 * math.pi * 997 * torch.arange(48000 * 35, dtype=torch.float64) / 48000)).float()
    assert lufs(torch.stack([long, torch.zeros_like(long)]), 48000) == pytest.approx(-3.01, abs=0.05)


def test_limiter_also_catches_peaks_between_the_samples() -> None:
    # At a quarter of the rate and 45 degrees every sample is 3 dB below the crest of the wave.
    wave = 1.2 * torch.sin(math.pi / 2 * torch.arange(RATE) + math.pi / 4).expand(2, -1) * torch.hann_window(RATE)
    assert wave.abs().max() < 0.89
    limited, cut = limit(wave, RATE)
    assert 2 < cut < 3
    assert resample(limited, RATE, 8 * RATE).abs().max() < 0.9
