# Experiments

All runs: 2026-12-23, RTX 2070 SUPER, Ryzen 5 5600, Python 3.11.18, PyTorch 2.14.1+cu126.
Raw output is in `runs/` (not in Git).

**FourierKAN has not beaten the best baseline overall in any experiment.** After tuning and
10,000 steps (E3) it is close to SIREN on unseen pitches, with a better attack, but worse at an
unseen velocity. SIREN is best overall. All E3 settings were at the edge of their search range,
so that ranking is provisional.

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

"True parameters" is the correct answer rendered with different random noise. E3 shows it is a
reference, not a floor.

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
convergence points.

## E3. Neural instrument, tuned, 10,000 steps (Phase 4)

Same data, splits and parameter count (FourierKAN 471,774; baselines 471,598). What changed
since E2, for all models: logarithmic time input, half the segments start at a note onset, 10x
envelope loss in the first 100 ms, cosine learning-rate decay.

### Attack fix

Envelope error in the first 100 ms, 1,000 steps, seed 0. Changes are cumulative:

| | FourierKAN | MLP | SIREN |
|---|---|---|---|
| Baseline | 0.263 | 0.264 | 0.257 |
| + more note onsets | 0.269 | 0.263 | 0.252 |
| + logarithmic time input | 0.224 | 0.231 | 0.234 |
| + 10x attack loss | **0.150** | **0.206** | **0.176** |

Sampling more onsets, the fix originally planned, did nothing on its own.

### Tuning

1,000 steps, seed 0, chosen on validation MR-STFT. FourierKAN and SIREN had 12 settings each,
the MLP four (learning rate only).

| Model | Searched | Chosen | Validation MR-STFT |
|---|---|---|---|
| FourierKAN | order 4/8/16, initial decay 1/2, lr 3e-4/1e-3 | order 4, width 148, decay 2, 3e-4 | 0.244 |
| SIREN | omega 3/10/30, lr 1e-5 to 1e-3 | omega 3, 3e-4 | 0.239 |
| MLP | lr 1e-4 to 3e-3 | 3e-3 | 0.290 |

Lower order and faster coefficient decay both helped FourierKAN: smoother was better.

**Every choice sat on an edge of its grid.** Probes past the edges, run after the final runs
and not used in them, all found something slightly better:

| Model | Best probe | Validation MR-STFT | Attack error |
|---|---|---|---|
| FourierKAN | decay 3, 3e-4 | 0.244 -> 0.229 | 0.022 -> 0.020 |
| SIREN | omega 2, 1e-3 | 0.239 -> 0.233 | 0.032 -> 0.027 |
| MLP | 1e-2 | 0.290 -> 0.283 | 0.203 -> 0.034 |

An order-2 FourierKAN scored 0.242 with 10% fewer parameters (424,252), so it is not a matched
comparison. These gains are single-seed and small.

### Final runs

10,000 steps, mean of 3 seeds, [min, max]; lower is better.

| Metric | True parameters | FourierKAN | MLP | SIREN |
|---|---|---|---|---|
| MR-STFT, unseen pitch | 0.227 | 0.229 [0.223, 0.235] | 0.232 [0.228, 0.237] | **0.224** [0.224, 0.224] |
| MR-STFT, unseen velocity | 0.251 | 0.299 [0.266, 0.335] | **0.254** [0.251, 0.257] | 0.257 [0.256, 0.257] |
| Harmonic error, unseen pitch, dB | 0 | 0.31 [0.27, 0.35] | 0.50 [0.37, 0.65] | **0.19** [0.19, 0.20] |
| Harmonic error, unseen velocity, dB | 0 | 1.06 [0.79, 1.35] | 0.51 [0.40, 0.64] | **0.37** [0.33, 0.39] |
| Noise-band error, unseen pitch, dB | 0 | 3.38 | 3.36 | 3.32 |
| Envelope error, unseen pitch | 0 | 0.0037 | 0.0046 | **0.0030** |
| Envelope error, unseen velocity | 0 | 0.0152 | 0.0044 | **0.0031** |
| Attack error, unseen pitch | 0 | **0.0037** | 0.0245 | 0.0094 |
| Attack error, unseen velocity | 0 | 0.0103 | 0.0221 | **0.0099** |

- All models improved greatly over E2. Settings, loss and length all changed, so the gain
  cannot be credited to any one of them.
- SIREN is the most accurate and most consistent overall.
- FourierKAN has the best attack on unseen pitches, but generalises worst to the unseen
  velocity (80, between trained 64 and 96) and varies most between seeds there. Validation
  could not reveal this, because it contains only trained velocities.
- On unseen pitch, the MR-STFT differences are too small to rank the models.
- In the plot of one unseen note (`runs/instrument_v2/comparison.png`, seed 0) the attack is
  present and E2's flutter and release swell are gone. **Nobody has compared the audio by ear.**

### The loss makes noise too quiet

All nine models predict noise bands about 3 dB too quiet (2.6 to 3.2 dB across seeds and
splits). The loss asks for this. The *true* parameters with their noise turned down score
better than the exact truth, on unseen pitches:

| Noise gain | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 (truth) |
|---|---|---|---|---|---|
| MR-STFT | 0.2275 | 0.2214 | **0.2198** | 0.2220 | 0.2273 |

Two different noise signals never match bin by bin, so a quieter guess costs less. The
true-parameter score is therefore a reference, **not a floor**, and scoring below it is not
better than perfect. E2 used the same STFT loss, so it is probably affected too.

### Cost

11.9 (FourierKAN), 12.0 (MLP) and 12.0 (SIREN) steps/s for seed 0, three runs at a time, so
about 14 minutes for each group of three. Seed 2 took twice as long. These are not isolated timings;
use E2's cost table to compare models. Peak VRAM 154 / 145 / 145 MiB.

## Limitations

- E2 stopped early and used untuned settings. E3 overturned its ranking.
- E3 is tuned on one seed, and better settings exist past the edges of its grids. The MLP had
  a third of the tuning runs.
- The target is smooth in time, pitch and velocity, which favours an MLP. Real instruments
  may not be.
- The same DSP engine makes the target and the reconstruction, so a perfect answer exists.
  Real recordings offer no such guarantee.
- CUDA training is not bit-reproducible: the same FourierKAN configuration (1e-3, seed 0)
  scored 0.713 and 0.670. CPU resume is bit-identical (tested). Treat gaps under about 0.05
  as ties; the MLP's lead is larger than that.
- Validation shares its pitches and velocities with training, in unseen combinations.

## Reproduce

```powershell
uv run python scripts/benchmark_functions.py speed
uv run python scripts/benchmark_functions.py fit --kind fourier_kan --signal sine   # each kind and signal
uv run python scripts/benchmark_functions.py report
uv run python scripts/benchmark_instruments.py speed
uv run python scripts/benchmark_instruments.py sweep
uv run python scripts/benchmark_instruments.py report
uv run python scripts/compare_v2.py attack   # E3; then tune, edge, final, report
```

SIREN at 3e-6 was a single extra `train.py` run outside the sweep.
