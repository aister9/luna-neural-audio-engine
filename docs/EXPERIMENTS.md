# Experiments

All runs: 2026-12-23, RTX 2070 SUPER, Ryzen 5 5600, Python 3.11.18, PyTorch 2.14.1+cu126.
Raw output is in `runs/` (not in Git).

**So far FourierKAN has not beaten the best baseline in either experiment.** SIREN is best at
fitting oscillating 1-D signals; a plain MLP is best at predicting instrument parameters.

## Environment

| Check | Measured |
|---|---|
| CUDA | Available, build 12.6, architecture sm_75 included in the build |
| CPU/GPU agreement (matmul, FFT, backward) | max difference 3.8e-10 |
| VRAM | 8 GB total, 7.0 GB free at check time |
| RAM / free disk | 31.9 GiB / 130 GiB |
| Environment / dataset size | 4.1 GB / 73 MB |

## E1. Function approximation (Phase 2)

Two hidden layers, about 4,600 parameters each (FourierKAN 4,641: width 16, order 8;
baselines 4,621). 1,024 training points, 1,500 full-batch AdamW steps, cosine decay. Learning
rate from {1e-3, 3e-3, 1e-2}, chosen on validation. Test RMS error divided by signal standard
deviation, mean of 3 seeds (1.0 means no better than predicting the mean):

| Signal | FourierKAN | MLP | SIREN |
|---|---|---|---|
| Sine | 0.0030 | 0.82 | **0.0004** |
| Harmonic | 0.0033 | 0.57 | **0.0007** |
| Amplitude modulated | 0.0042 | 1.00 | **0.0009** |
| Frequency modulated | 0.0041 | 0.95 | **0.0005** |
| Time-varying harmonic | 0.0038 | 0.27 | **0.0008** |

| Cost | FourierKAN | MLP | SIREN |
|---|---|---|---|
| GPU training step, ms | 2.37 | 1.73 | 2.00 |
| 1,500 steps, s (step time x steps) | 3.5 | 2.6 | 3.0 |
| Inference, million points/s | 22.8 | 65.9 | 55.5 |
| Peak training memory, MiB | 21.6 | 17.9 | 18.1 |

Limits: the fits ran on CPU and the costs were measured separately on GPU. The MLP chose the
highest learning rate tried and SIREN sometimes the lowest, so both might improve with a wider
search. The MLP has no Fourier-feature input, which is the usual remedy for its weakness here.

## E2. Neural instrument, 1,000 steps (Phase 4)

Target: `synthetic_001`. Three hidden layers; FourierKAN width 64, order 16 (471,330
parameters), baselines 471,598. Batch of 4 one-second segments, AdamW, loss = multi-resolution
STFT + harmonic log-amplitude + envelope. Noise bands get no direct supervision.

Splits: 756 train, 84 validation, 192 test notes at 6 unseen pitches, 120 at an unseen
velocity. Each model used its best learning rate on validation (FourierKAN and MLP 3e-4,
SIREN 1e-5). Mean of 3 seeds, [min, max]; lower is better.

| Metric | True parameters | FourierKAN | MLP | SIREN |
|---|---|---|---|---|
| MR-STFT, unseen pitch | 0.227 | 0.607 [0.592, 0.615] | **0.409** [0.396, 0.417] | 0.515 [0.509, 0.523] |
| MR-STFT, unseen velocity | 0.251 | 0.719 [0.665, 0.815] | **0.432** [0.425, 0.441] | 0.730 [0.633, 0.799] |
| Harmonic error, unseen pitch, dB | 0 | 5.07 | **1.78** | 3.68 |
| Noise-band error, unseen pitch, dB | 0 | 9.06 | 4.89 | **4.75** |
| Envelope error, unseen pitch | 0 | 0.079 | **0.034** | 0.102 |

"True parameters" is the floor: the correct answer rendered with different random noise.

Validation MR-STFT by learning rate, seed 0:

| | 3e-6 | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|---|---|---|
| FourierKAN | - | 1.791 | 1.554 | 0.889 | **0.599** | 0.713 | 1.354 |
| MLP | - | 0.764 | 0.569 | 0.455 | **0.386** | 0.400 | 0.419 |
| SIREN | 1.093 | **0.480** | 0.542 | 0.720 | 1.179 | 1.547 | 1.353 |

The first sweep stopped at 1e-4 and ranked SIREN last. Widening it changed that order.

| Cost | FourierKAN | MLP | SIREN |
|---|---|---|---|
| Training step (STFT loss only), ms | 23.9 | 26.0 | 24.0 |
| Peak training VRAM, full loop, MiB | 168 | 145 | 145 |
| Render a 2 s note, GPU / CPU, ms | 4.4 / 11.9 | 4.9 / 9.8 | 5.4 / 9.9 |
| Control network alone, 2 s note, GPU, ms | 1.88 | 1.70 | 1.72 |

Step-time differences between models are within background noise: other programs held the GPU
at 20-49%. Audio synthesis and the loss dominate, so the choice of network barely matters for
speed. All models render over 100 times faster than real time, even on CPU.

### What the plots show

On an unseen pitch (`runs/instrument_1000/comparison.png`, made with seed 0):

- FourierKAN's loudness flutters irregularly through the note.
- The MLP is smooth and closest overall.
- SIREN is smooth while the note is held, but swells again after note-off instead of fading.
- **No model reproduced the attack.** All start near full level instead of rising.

Nobody has compared the WAV files by ear yet.

### Full training time

FourierKAN alone on a nearly idle GPU: 1,000 steps in 30.6 s, 32.7 steps/s. With another
program saturating the GPU, a 100-step run managed 13.6 steps/s.

| Steps | At 32.7 steps/s | At 13.6 steps/s |
|---|---|---|
| 10,000 | 5 min | 12 min |
| 50,000 | 25 min | 61 min |

Per model and seed, validation time excluded. Step counts are planning values, not known
convergence points. **No run longer than 1,000 steps has been made.**

## Limitations

- 1,000 steps is early. FourierKAN was still improving, so the ranking could change.
- The target is smooth in time, pitch and velocity, which favours an MLP. Real instruments
  may not be.
- The same DSP engine makes the target and the reconstruction, so a perfect answer exists.
  Real recordings offer no such guarantee.
- CUDA training is not bit-reproducible: the same FourierKAN configuration (1e-3, seed 0)
  scored 0.713 and 0.670. CPU resume is bit-identical (tested). Treat gaps under about 0.05
  as ties; the MLP's lead is larger than that.
- FourierKAN's initialisation and order, and SIREN's omega of 30, were not tuned.
- Validation shares its pitches and velocities with training, in unseen combinations.

## Reproduce

```powershell
uv run python scripts/benchmark_functions.py speed
uv run python scripts/benchmark_functions.py fit --kind fourier_kan --signal sine   # each kind and signal
uv run python scripts/benchmark_functions.py report
uv run python scripts/benchmark_instruments.py speed
uv run python scripts/benchmark_instruments.py sweep
uv run python scripts/benchmark_instruments.py report
```

SIREN at 3e-6 was a single extra `train.py` run outside the sweep.
