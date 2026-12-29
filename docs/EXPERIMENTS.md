# Experiments

All runs: 2026-12-23, RTX 2070 SUPER, Ryzen 5 5600, Python 3.11.18, PyTorch 2.14.1+cu126.
Raw output is in `runs/` (not in Git).

**FourierKAN has not beaten the best baseline overall in any experiment.** In the fairest
comparison so far (E4) a plain MLP is best. FourierKAN and SIREN fit trained velocities more
closely, but go wrong between them.

**On a recorded reed (E5) FourierKAN shows its first clear advantage: it reproduces the notes it
was trained on best**, at 1.1 dB harmonic error against 2.0 (SIREN) and 3.9 (MLP). That does not
carry over to unseen notes, where all three are about 4 to 5 dB off and none beats a simple blend
of neighbouring notes on overall sound.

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

## E4. Unbiased noise loss, wider tuning, 10,000 steps (Phase 4)

Changes from E3, for all models:

- **Loss.** An energy distance replaces the STFT loss: each prediction is rendered with two
  noises x, x' and scored as E d(x, target) - E d(x, x') / 2. d is the E3 STFT distance.
- **Validation velocity.** Velocity 48 moved from training to validation, so 652 notes train
  (E3: 756) and 188 validate. Test notes are unchanged.
- **Tuning.** One rule: start from 8 settings, then try the neighbours of the best until none is
  better (limit 24). 1,000 steps, seed 0. All settings have 468k-474k parameters.

E3 and E4 scores are therefore not directly comparable.

### The loss now prefers the true noise level

Score of the true parameters with their noise scaled, on validation:

| Noise gain | 0.7 | 0.8 | 0.9 | 1.0 (truth) | 1.1 | 1.2 |
|---|---|---|---|---|---|---|
| Old STFT loss | 0.2132 | **0.2118** | 0.2141 | 0.2195 | 0.2275 | 0.2377 |
| Energy distance | 0.1261 | 0.1167 | 0.1115 | **0.1099** | 0.1112 | 0.1150 |

### Tuning

| Model | Settings tried | Chosen | Validation score |
|---|---|---|---|
| FourierKAN | 23 | order 4, initial decay 6, lr 3e-4 | 0.133 |
| SIREN | 10 | omega 2, lr 1e-3 | 0.135 |
| MLP | 9 | 4 hidden layers, lr 1e-2 | 0.180 |

FourierKAN's decay is the last value on its ladder, so a steeper one might do better.

### Final runs

Best validation checkpoint, mean of 3 seeds, [min, max]. Closest to the truth is best.

| Metric | True parameters | FourierKAN | MLP | SIREN |
|---|---|---|---|---|
| Energy distance, unseen pitch | 0.114 | 0.133 [0.129, 0.135] | **0.119** [0.117, 0.120] | 0.138 [0.128, 0.143] |
| Energy distance, unseen velocity | 0.126 | 0.164 [0.149, 0.176] | **0.130** [0.128, 0.132] | 0.159 [0.142, 0.181] |
| Harmonic error, unseen pitch, dB | 0 | 0.60 [0.58, 0.65] | **0.31** [0.22, 0.39] | 0.74 [0.47, 0.90] |
| Harmonic error, unseen velocity, dB | 0 | 0.93 [0.75, 1.15] | **0.27** [0.18, 0.38] | 0.85 [0.46, 1.23] |
| Envelope error, unseen pitch | 0 | 0.0053 | **0.0032** | 0.0120 |
| Envelope error, unseen velocity | 0 | 0.0067 | **0.0031** | 0.0138 |
| Attack error, unseen pitch | 0 | **0.0066** [0.0050, 0.0087] | 0.0097 [0.0040, 0.0149] | 0.0181 [0.0106, 0.0231] |
| Noise-band error, unseen pitch, dB | 0 | **2.07** | 3.57 | 2.69 |

**The MLP is best, on both test splits and in every seed's energy distance.** FourierKAN has the
lowest mean attack error, but its range overlaps the MLP's, and the lowest noise-band error.

### Why: the periodic models go wrong between trained velocities

Harmonic error in dB at the last step, mean of 3 seeds:

| | FourierKAN | MLP | SIREN |
|---|---|---|---|
| Validation, trained velocities | 0.16 | 0.27 | **0.11** |
| Validation, velocity 48 (never trained) | 1.70 | **0.34** | 1.49 |

FourierKAN and SIREN fit what they saw better than the MLP does, then miss between the trained
velocities. Only 6 velocities are trained, and 32 and 64 are the neighbours of 48. For the
same reason both peaked before 10,000 steps and all six of their runs ended with a worse
validation score than their 1,000-step tuning winner.

The checkpoint rule matters: choosing by velocity 48 costs them accuracy elsewhere. With the
last checkpoint, SIREN ties the MLP on harmonic error at unseen pitches (0.30 and 0.31 dB). The
MLP still leads both test splits on energy distance (pitch 0.119, against 0.127 for SIREN and
0.130 for FourierKAN; velocity 0.130, 0.143, 0.161).

### Noise level: fixed where it is loud

Mean noise-band bias on unseen pitches by true band level, range over seeds:

| True level | E3, all models | FourierKAN | MLP | SIREN |
|---|---|---|---|---|
| -50 to -40 dB | -2.4 to -2.0 | -0.2 to +0.2 | -0.6 to -0.1 | -0.5 to 0.0 |
| -60 to -50 dB | -3.1 to -2.9 | -0.2 to +0.1 | -4.0 to 0.0 | -3.0 to -0.1 |
| -70 to -60 dB | -4.2 to -3.5 | -0.1 to +0.2 | -7.6 to -0.5 | -3.6 to 0.0 |

FourierKAN learned the right level throughout this range. Some MLP and SIREN seeds still set
quiet bands too low. Bands above -40 dB (2% of them, at the attack) remain 0.5 to 6 dB low.
Total noise power is now 0.6 to 2.4 dB too *high* (E3: 1.2 to 2.2 dB too low); the cause has not
been investigated.

### Cost and incident

Peak VRAM 193 / 184 / 184 MiB. No useful speed comparison: other programs filled the GPU's 8 GB,
Windows paged GPU memory, and three parallel runs nearly stopped for 40 minutes. They resumed
from checkpoints, two at a time. Seed 2 of all models then ran at 19 to 20 steps/s.

## Phase 5 preparation: estimating targets from recordings

Recordings have no true parameters, so `lnae.datasets.analysis` estimates pitch, harmonics and
noise. Checked on synthetic notes where the truth is known (33 notes, starting 17 cents off;
harmonic level relative to the strongest):

| MIDI pitch | Pitch error | Harmonics 0 to -20 dB | -20 to -40 dB | -40 to -60 dB |
|---|---|---|---|---|
| 35-47 | 0.04 cents | 0.04 dB | 0.34 dB (92% usable) | 1.08 dB (30%) |
| 48-59 | 0.06 cents | 0.06 dB | 0.49 dB (87%) | 1.03 dB (25%) |
| 60-77 | 0.06 cents | 0.10 dB | 0.57 dB (84%) | 0.75 dB (45%) |

"Usable" harmonics stand clear of the noise. The others are flagged and take no part in the
harmonic loss or error. Error in the first 100 ms is 0.5 to 1% of peak level. On 58 notes of
`synthetic_001`, noise bands come out 0.2 dB low on average. The synthetic notes have steady
pitch and smooth spectra; accuracy on real notes cannot be measured directly.

Resynthesising a quarter of the reed's notes from their own estimates (energy distance):

| MIDI pitch | One pitch per note, all FFT sizes | Pitch track, all sizes | Pitch track, 512 and up |
|---|---|---|---|
| 35-47 | 0.563 | 0.517 | 0.199 |
| 48-59 | 0.381 | 0.274 | 0.189 |
| 60-77 | 0.267 | 0.190 | 0.223 |

- FFT windows of 128 and 256 are shorter than two periods of low notes, so they compare
  harmonic phases, which the engine does not model. Recordings therefore use 512, 1024 and
  2048; fast attacks rely on the envelope loss. Columns with different sizes measure different
  things, so only the first two compare directly.
- Pitch wobbles by 1.6 to 15 cents (median 4.6). Batches carry the measured pitch track, so
  models are compared on timbre. Playing new notes will need a pitch model or a steady pitch.

Prepared set `reed_acoustic_011`: 214 of 215 notes. `035-025` was rejected: it sounds 98 cents
below its label. Train 127, validation 16 (4 unseen pitches), test 35 (7 unseen pitches) and 36
(unseen velocity 75). Scored with the estimates themselves, energy distance is 0.21 to 0.23 on
every split. That is a reference, not a floor.

## E5. A recorded reed, 10,000 steps (Phase 5)

`reed_acoustic_011`, 127 training notes. Eight settings per model, 3,000 steps each, chosen by
validation energy distance on 4 unseen pitches; then 3 seeds of 10,000 steps. 471k-474k
parameters. Chosen: FourierKAN order 4, decay 6, lr 3e-4; SIREN omega 3, lr 3e-4; MLP 4 layers,
lr 1e-2. FourierKAN's decay and the MLP's learning rate are at the edge of their grids.

"Blend" uses no network: it averages the nearest training notes in pitch and velocity.
"Estimates" is the recording's own analysis, resynthesised.

### Notes seen in training (last checkpoint, mean of 3 seeds, [min, max])

| Metric | Estimates | FourierKAN | MLP | SIREN |
|---|---|---|---|---|
| Energy distance | 0.207 | **0.237** [0.237, 0.238] | 0.589 [0.584, 0.598] | 0.339 [0.334, 0.343] |
| Harmonic error, dB | 0 | **1.10** [1.09, 1.12] | 3.90 [3.86, 3.97] | 2.00 [1.97, 2.03] |
| Envelope error | 0 | **0.011** | 0.052 | 0.028 |

At equal size and training length FourierKAN stores these notes far more accurately. Settings
were chosen for unseen pitches, not for this, so each model might do better if tuned for it.

### Unseen notes (best validation checkpoint)

| Metric | Estimates | Blend | FourierKAN | MLP | SIREN |
|---|---|---|---|---|---|
| Energy distance, unseen pitch | 0.219 | **0.765** | 0.784 [0.760, 0.817] | 0.779 [0.750, 0.795] | 0.766 [0.700, 0.843] |
| Energy distance, unseen velocity | 0.216 | **0.573** | 0.636 [0.607, 0.668] | 0.711 [0.628, 0.760] | 0.597 [0.560, 0.627] |
| Harmonic error, unseen pitch, dB | 0 | 5.85 | 4.63 | 4.77 | **4.52** |
| Harmonic error, unseen velocity, dB | 0 | 5.08 | 4.44 | 4.63 | **4.10** |
| Noise-band error, unseen pitch, dB | 0 | **4.63** | 8.22 | 10.56 | 8.20 |
| Attack error, unseen pitch | 0 | 0.119 | 0.118 | 0.117 | 0.123 |

- On unseen pitches the models tie: every seed range overlaps.
- On the unseen velocity SIREN leads. With the last checkpoint its lead is clear: 0.567 [0.557,
  0.577] against 0.629 [0.607, 0.647] for FourierKAN and 0.638 [0.632, 0.646] for the MLP.
- The networks beat the blend on harmonics by 0.5 to 1.3 dB, but not on energy distance. Their
  noise bands are much worse, even on training notes (7 to 11 dB), and mostly too quiet. Noise
  is learned only through the audio loss.
- Neighbouring notes of this reed differ by about 5 to 7 dB per harmonic. Pitch and velocity do
  not predict those differences well, so a large part of the error on unseen notes may be
  unavoidable with 127 notes.

Limits: one instrument, one tuning seed, 16 validation notes, and targets that are estimates.
Nobody has compared the audio by ear.

## E6. Direct noise supervision, and a reed to play (Phase 5)

`noise_weight` adds an L1 loss on log noise bands against the estimates, in sounding frames.
Checked with FourierKAN (E5 settings, 3,000 steps, one seed, E5 splits, last checkpoint):

| Metric | weight 0 | weight 0.3 | weight 1 |
|---|---|---|---|
| Noise-band error, trained notes, dB | 6.74 | 3.53 | **3.15** |
| Noise-band error, unseen pitch, dB | 7.79 | 5.04 | **4.79** |
| Noise-band error, unseen velocity, dB | 7.37 | 4.61 | **4.32** |
| Noise level bias, trained notes, dB | -2.53 | -0.48 | **-0.29** |
| Harmonic error, trained notes, dB | 1.88 | 1.88 | 1.90 |
| Energy distance, trained notes | **0.320** | 0.324 | 0.327 |
| Energy distance, validation | **0.807** | 0.821 | 0.828 |

Noise bands are much closer to the estimates and harmonics are unchanged. The overall sound score
did not improve; the differences are within the seed range of E5. MLP and SIREN were not rerun.

`configs/reed_play.yaml` then trained FourierKAN on all 214 notes for 10,000 steps (one seed,
471k parameters, 5.6 minutes, 222 MiB). Nothing is held out, so these are reproduction scores:

| | Energy distance | Harmonics, dB | Noise bands, dB | Noise bias, dB | Envelope | Attack |
|---|---|---|---|---|---|---|
| Estimates | 0.211 | 0 | 0 | 0 | 0 | 0 |
| FourierKAN | 0.279 | 1.48 | 2.84 | -0.27 | 0.017 | 0.050 |

No note is worse than 2.8 dB in harmonics; the worst energy distance is 0.458 (pitch 59, velocity 127).

**Short notes release too slowly.** Every recording holds the note for 3 s, so an earlier note-off
is outside the training data. Mean level change 100 ms after note-off, over 12 notes: -24.5 dB
after 3 s, -9.0 dB after 1 s, -7.1 dB after 0.3 s, -5.9 dB after 0.15 s.

Fixed at playing time, without retraining: `Performer` asks the network only about the 3 s note,
and a note-off at any moment then follows that note's learned fade. The same measurement now gives
-24.5 to -24.8 dB for every length from 0.15 to 6 s. There are no recordings of short notes, so
whether a real short note fades like a 3 s note cannot be checked with this data.

## E7. Electric bass and electric piano (Phase 5)

Chosen from all 10 bass and 8 keyboard instruments of NSynth validation and test by resynthesising
their own estimates (12 to 14 notes each) and by the velocity survey. `bass_electronic_018` is the
brightest of three electric basses that all resynthesise well (0.07 to 0.10).
`keyboard_electronic_003` resynthesises best among the keyboards (0.117, against 0.251 for the one
acoustic piano, whose partials are not harmonic) and its velocities are different recordings.

FourierKAN with the E6 settings, all notes, one seed, 471k parameters. These are reproduction
scores; nothing is held out, and MLP and SIREN were not trained.

| | Notes | Steps | Energy distance (estimates) | Harmonics, dB | Noise bands, dB | Envelope | Attack |
|---|---|---|---|---|---|---|---|
| Bass | 209 | 10,000 | 0.145 (0.136) | 1.37 | 1.82 | 0.004 | 0.015 |
| Electric piano | 365 | 15,000 | 0.341 (0.157) | 2.21 | 3.32 | 0.057 | 0.150 |

- The bass starts too early: its level is 15.7 dB off at 20 ms, but 0.6 dB at 50 ms.
- **The piano's recordings contain a tremolo of about 5 Hz whose phase differs from note to note.**
  The model cannot know that phase and learned the average, a piano without tremolo. That explains
  the envelope and attack errors, and probably most of the energy distance.
- The bass's velocities are mostly the same recording, so harder notes get louder but hardly brighter.
- Training took 12 and 15 minutes at 14 to 17 steps/s, with other programs using the GPU and CPU.

Notes longer than 3 s continue at the mean slope of the last trained second (`decays: true`). This is
an extrapolation; no longer recording exists to check it.


## E8: many instruments, and expression

All 53 instruments of NSynth validation and test were screened by resynthesising 8 notes each from
their estimates. 18 were trained with the E6 settings on every note in range (one seed, 471k
parameters, nothing held out). These are reproduction scores; MLP and SIREN were not trained.

Rule for `instruments.yaml`, set after the first 12 results were seen: harmonic error at most 3 dB, and energy
distance at most twice that of the estimates. "Harmonics" is over all notes at full length.

| Name | NSynth source | Notes | Steps | Energy distance (estimates) | Harmonics, dB | Listed |
|---|---|---|---|---|---|---|
| synthbass | bass_synthetic_135 | 165 | 10,000 | 0.061 (0.083) | 0.85 | yes |
| guitar | guitar_acoustic_010 | 225 | 10,000 | 0.120 (0.098) | 1.88 | yes |
| eguitar | guitar_electronic_028 | 225 | 10,000 | 0.120 (0.114) | 0.89 | yes |
| highreed | reed_acoustic_018 | 175 | 10,000 | 0.162 (0.139) | 1.07 | yes |
| flute | flute_acoustic_002 | 150 | 10,000 | 0.349 (0.280) | 1.89 | yes |
| lowstrings | string_acoustic_071 | 140 | 10,000 | 0.308 (0.178) | 2.71 | yes |
| pizzicato | string_acoustic_056 | 220 | 10,000 | 0.181 (0.147) | 2.03 | yes |
| lowbrass | brass_acoustic_059 | 170 | 10,000 | 0.237 (0.132) | 2.01 | yes |
| piano | keyboard_acoustic_004 | 320 | 30,000 | 0.287 (0.296) | 1.89 | yes |
| trumpet | brass_acoustic_016 | 190 | 10,000 | 0.357 (0.299) | 0.96 | yes |
| nylon | guitar_acoustic_014 | 225 | 10,000 | 0.144 (0.145) | 1.14 | yes |
| clav | keyboard_electronic_002 | 305 | 10,000 | 0.138 (0.149) | 0.43 | yes |
| pluck | bass_synthetic_068 | 305 | 10,000 | 0.131 (0.134) | 0.86 | yes |
| mallet | mallet_acoustic_056 | 118 | 10,000 | 0.294 (0.304) | 1.50 | yes |
| lowreed | reed_acoustic_037 | 230 | 30,000 | 0.232 (0.157) | 2.11 | yes |
| brass | brass_acoustic_006 | 225 | 30,000 | 0.425 (0.283) | 2.69 | yes |
| organ | organ_electronic_104 | 245 | 60,000 | 0.278 (0.222) | 3.02 | exception |
| pad | organ_electronic_028 | 245 | 30,000 | 0.191 (0.119) | 2.58 | yes |

- **Longer training helped every instrument that first missed the limits.** From 10,000 to 30,000
  steps the harmonic error fell for piano (4.20 to 1.89 dB), pad (3.73 to 2.58), brass (3.33 to 2.69) and
  lowreed (2.81 to 2.11). The organ went 4.48, 3.51, 3.02 dB at 10,000, 30,000 and 60,000 steps and
  still misses the limit by 0.02 dB; it is listed because the user listened and approved it. The instruments that passed at 10,000 steps were not trained longer.
- A score close to the estimates does not mean close to the recording. The engine has no
  inharmonic partials, so the piano's estimates are themselves poor (up to 0.57 in screening).
- pluck attacks are 7.4 dB off at 20 ms, trumpet 4.1 dB and lowreed 3.0 dB.
- The mallet recordings are about 20 dB quieter than the others; its gain of 6 also raises their noise.
- Many velocities are nearly copies, so louder notes are often not brighter.

**Expression.** Slow drift of held notes, median over 8 notes, was 0.6 to 1.6 cents and 0.2 to 1.2 dB
for the listed sustained instruments; the performer uses these values. Slurs, vibrato depth and strum
times are choices, not measurements. In the demo's lead, energy above 6.2 kHz at slurs had a median
3.5 dB below that of first attacks, so joins add no audible click by this measure. Vibrato switched
harmonics on and off at 8 kHz (broadband noise at -33 dB of a harmonic there); they now fade over 300 Hz.
Nobody but the user can judge how natural it sounds; no blind test was made.

## E9: 44.1 kHz trial with a trumpet and a singer

44.1 kHz, control rate 252 Hz, 128 harmonics, 65 noise bands, FourierKAN with 471k to 506k parameters,
15,000 steps, one seed, FFT sizes 4096 to 1024. 24 minutes each, both at once at 10 steps/s.
Every eighth trumpet note and every twelfth sung note was held out at random. Their pitches
mostly occur in training, so this tests unseen takes and dynamics, not unseen pitches.

| | Notes | Energy distance, trained (estimates) | Harmonics, trained | Energy distance, held out (estimates) | Harmonics, held out |
|---|---|---|---|---|---|
| TinySOL trumpet in C | 96 | 0.152 (0.115) | 1.21 dB | 0.402 (0.125) | 3.89 dB |
| VocalSet female8, five vowels | 460 | 0.373 (0.210) | 3.34 dB | 0.599 (0.204) | 6.38 dB |

- **The trumpet meets the E8 limits on trained notes; the singer misses the harmonic limit.**
  Held-out notes are clearly worse in both: with so few notes, an instrument to play should train on all.
- **Dynamics now change the tone.** The same phrase soft, medium, loud has its spectral centroid at 972,
  1238, 2708 Hz; the NSynth trumpet has 3194, 4950, 5290 Hz. Loud notes carry -19 dB of their energy above 8 kHz.
- Soft notes are about 23 dB below loud ones, so the loss would ignore them. `even_out` divides by
  (velocity / 127)^2, which `Performer` multiplies back.
- `MovingAnalyser` gives each frame its own fundamental. On a synthetic 660 Hz tone with 60 cents of vibrato the
  harmonic error fell from 2.67 to 0.16 dB.
- Sung vowels differ in the right direction (i and e have energy at 1.3 to 2.5 kHz, a, o and u do not), but the
  band from 2.5 to 4 kHz of a is 17 dB too weak at G4.
- Only 37 sung notes have a true onset, and velocity is loudness in files that were probably levelled one by one.

The choir demo stacks 10 copies of this one singer per part, differing in tuning, timing, vibrato and throat size.

### E9 continued: 13 more instruments and four singers

Same model and settings. Trained on **all** notes, so nothing here measures unseen notes. Instruments
15,000 steps, singers 30,000, two at once at about 15 steps/s. One take per pitch and dynamic marking.
20 evenly spaced notes per model; the E8 limits are 3 dB and 2 times the estimates' energy distance.

| | Harmonics | Energy distance (estimates) | Ratio | Within the limits |
|---|---|---|---|---|
| Tuba | 1.17 dB | 0.124 (0.087) | 1.42 | yes |
| Trombone | 1.30 dB | 0.118 (0.057) | 2.08 | no |
| Bassoon | 1.38 dB | 0.139 (0.086) | 1.62 | yes |
| Alto saxophone | 1.44 dB | 0.144 (0.077) | 1.87 | yes |
| Oboe | 1.58 dB | 0.160 (0.094) | 1.71 | yes |
| Flute | 1.89 dB | 0.201 (0.109) | 1.84 | yes |
| French horn | 1.94 dB | 0.162 (0.089) | 1.83 | yes |
| Violin | 2.44 dB | 0.335 (0.180) | 1.86 | yes |
| Contrabass | 2.65 dB | 0.274 (0.131) | 2.09 | no |
| Viola | 2.72 dB | 0.355 (0.157) | 2.27 | no |
| Clarinet | 2.76 dB | 0.233 (0.077) | 3.02 | no |
| Cello | 2.84 dB | 0.391 (0.174) | 2.24 | no |
| Accordion | 3.72 dB | 0.422 (0.097) | 4.37 | no |
| Baritone (male1) | 2.55 dB | 0.305 (0.178) | 1.71 | yes |
| Tenor (male3) | 2.68 dB | 0.374 (0.244) | 1.53 | yes |
| Soprano (female2) | 2.80 dB | 0.328 (0.254) | 1.29 | yes |
| Soprano (female8) | 2.96 dB | 0.347 (0.212) | 1.63 | yes |

- Seven instruments and the four singers are registered. The other six wait for longer training.
- Following the pitch lowered the estimates' own energy distance on a sample of violin notes from 0.339 to 0.229,
  contrabass 0.167 to 0.159, tuba 0.091 to 0.085, flute 0.147 to 0.136. Bowed strings and flute use it.
- female8 gets hardly brighter with loudness: on "a" at A4 the centroid is 623, 678, 618 Hz (soft, medium, loud)
  against 816, 1019, 1224 Hz recorded. The other singers follow their recordings more closely.
- The singers cover B2 to E5 (men; both together only to G4) and B3 to A#5 (women; both together only to G5). There is no true bass and no low alto.
- With 128 harmonics a 41 Hz note has none above 5.3 kHz; noise bands stand in for the rest.
- `all_notes` used to validate on every note. 140 notes of up to 9 s took over 5 minutes per validation and filled
  the GPU. `val_notes` and smaller validation batches fixed both; runs before this change are not affected in quality.

### Longer training, and short strings

2026-12-27, one seed, trained within the limits of `train_wideband.py`. 20 evenly spaced notes per model, as above.
TinySOL: 30,000 steps on all notes. Short strings of VSCO 2 CE: 10,000 steps on the first take of 40 notes (20 pitches,
soft and loud); the second take is held out.

| | Harmonics | Energy distance (estimates) | Ratio | Listed |
|---|---|---|---|---|
| Trombone | 0.84 dB | 0.114 (0.076) | 1.49 | yes |
| Contrabass | 2.24 dB | 0.246 (0.143) | 1.72 | yes |
| Cello | 2.47 dB | 0.335 (0.170) | 1.97 | yes |
| Clarinet | 1.66 dB | 0.154 (0.082) | 1.88 | yes |
| Accordion | 2.73 dB | 0.242 (0.109) | 2.21 | by ear |
| Viola | 2.31 dB | 0.302 (0.150) | 2.01 | by ear |
| Spiccato, trained take | 1.19 dB | 0.223 (0.210) | 1.06 | yes |
| Pizzicato, trained take | 1.25 dB | 0.222 (0.223) | 0.99 | yes |
| Spiccato, held-out take | 5.87 dB | 0.566 (0.197) | 2.87 | |
| Pizzicato, held-out take | 6.20 dB | 0.663 (0.238) | 2.79 | |

Viola and accordion miss the limit of 2; the user listened to a short sample of each and approved them.
The short strings are listed by their trained takes, the rule used for every other instrument. The model repeats the
stroke it learned; how much two real takes differ from each other was not measured.

## Peak memory of rendering

2026-12-27, whole process, 2 processor threads. "Before" is commit 598a909. PyTorch with CUDA alone takes 490 to 495 MB of RAM.

| Song | Device | RAM before | RAM after | VRAM before | VRAM after |
|---|---|---|---|---|---|
| four_chord_morning, 78 s | GPU | 1573 MB | 1172 MB | 466 MB | 66 MB |
| ashen_king, 72 s, choirs of 12 | GPU | 2008 MB | 1167 MB | 732 MB | 104 MB |
| string_drive, 10 s | CPU | 1037 MB | 581 MB | | |
| four_chord_morning, 78 s | CPU | not measured | 680 MB | | |
| ashen_king, 72 s | CPU | not measured | 729 MB | | |
| ashen_king, export for a game | GPU | not measured | 1308 MB | not measured | 103 MB |

- The rows of ashen_king are its score of commit 598a909 (v5), which has 16 parts. The final score (v6) has 21: 740 MB on the
  CPU, 1133 MB and 110 MB of VRAM on the GPU, 1318 MB and 108 MB for the export; measured at the same time, 2026-12-28.
- Later on 2026-12-28 the GPU got blocks of 4 s instead of 0.25 s, because it was idle between short ones. 60 phrases of
  ashen_king, sizes alternating under the same outside load, best of 3: 40 ms per phrase with 0.25 s, 18 with 1 s, 15 with 2 s,
  12 with 4 s. honeybell_quay (73 s): 27, 10 to 12, 9 and 8 s; blocks of 8 s were no faster and took 745 MB of VRAM. Files differ by
  -72 dB or less relative to the song.
- With 4 s, RAM and VRAM: ashen_king v6 1263 and 435 MB (562 reserved), four_chord_morning 1174 and 152 MB, export of
  ashen_king 1430 and 431 MB (992 reserved). Whole-song times vary several-fold with other programs, so none is given.
- On the CPU longer blocks gained nothing (30 to 37 ms per note at every size), so it keeps 0.25 s: ashen_king 747 MB, 291 s.

## E10: why it sounded mechanical (2026-12-28)

The user found five songs "a bit electronic". Recordings (`data/wideband`) and our notes went through the same analyser. Medians of 4 to 10 notes.

| | Violin rec. | before | after | Flute rec. | before | after | Clarinet rec. | before | after |
|---|---|---|---|---|---|---|---|---|---|
| Partials, 4 to 9 Hz, dB | 0.88 | 0.21 | 1.06 | 0.42 | 0.18 | 0.52 | 0.91 | 0.34 | 0.44 |
| Partials, 9 to 30 Hz, dB | 0.65 | 0.26 | 0.47 | 0.40 | 0.18 | 0.22 | 0.57 | 0.35 | 0.34 |
| Share common to all, below 4 Hz | 0.19 | 0.66 | 0.40 | 0.40 | 0.75 | 0.49 | 0.10 | 0.12 | 0.15 |
| Pitch, 9 to 30 Hz, cents | 0.82 | 0.07 | 0.89 | 0.48 | 0.06 | 0.61 | 0.47 | 0.04 | 0.27 |

"Before" was measured without vibrato, "after" with each instrument's own.

- **Runaway noise.** In low notes one noise band was 10 to 30 dB too loud; the spectral loss barely sees it. Level between the partials
  below 1.2 kHz, recording / before / after: contrabass -38.6 / -18.8 / -38.5 dB, viola -34.7 / -23.4 / -36.5, accordion
  -40.2 / -11.8 / -36.0. The energy distance hardly changed (contrabass 0.224 to 0.232, accordion 0.288 to 0.299: slightly
  worse), so E8 scores do not show this fault. 21 checkpoints carry a correction; decaying instruments are left alone.
- **Repeated notes.** Partials of two real takes differ by 3.4 (spiccato) and 3.6 dB (pizzicato); ours by 0.4, now 3.4 and 3.8.
- **Vibrato.** Partials moved 0.02 dB per cent in the violin against 0.17 recorded; now 0.16.
- **Not repaired.** Violin and trumpet notes rise more slowly than recorded (377 against 218 ms, 472 against 143). The clarinet is
  still too steady. Brass partials really move together, ours too little so above 9 Hz.
- Amounts for choirs and NSynth instruments are estimates, not measurements.
- The user compared the same passages before and after: "less" mechanical. One listener, not blind.
- VRAM is the peak in tensors. The allocator reserved 98 to 134 MB, and the driver takes more for every process.
- On the GPU most of the remaining RAM is CUDA: opening it and a few operations brought an empty process to 732 MB.
- Old and new files differ by -80 to -91 dB below full scale, at songs of -17 to -19 dB: filters no longer wrap around the ends.
- Render times fell in every pair (139 to 23 s, 120 to 92 s, 43 to 28 s), but the computer was busier during the old runs, so
  how much is due to the code is not known.

## Limitations

- E2 stopped early and used untuned settings. E3 overturned its ranking.
- E3 is tuned on one seed, and better settings exist past the edges of its grids. The MLP had
  a third of the tuning runs.
- The leader changed from SIREN (E3) to MLP (E4). Loss, training notes and settings all
  changed, so no single cause is proven.
- E4 chooses settings after 1,000 steps, which did not predict 10,000: the MLP was last then.
  Settings for FourierKAN and SIREN might differ if tuned at full length.
- Only 6 or 7 trained velocities. Data with denser velocities may favour other models.
- The target is smooth in time, pitch and velocity, which favours an MLP. Real instruments
  may not be.
- The same DSP engine makes the target and the reconstruction, so a perfect answer exists.
  Real recordings offer no such guarantee.
- CUDA training is not bit-reproducible: the same FourierKAN configuration (1e-3, seed 0)
  scored 0.713 and 0.670. CPU resume is bit-identical (tested). Treat gaps under about 0.05
  as ties; the MLP's lead is larger than that.
- Validation shares its pitches and velocities with training, in unseen combinations.

## Listening reviews of The Ashen King

GPT-6.3-Astra at maximum effort, 2026-12-27, one answer per comparison, overall score out of 10:

| Comparison (first heard, second heard) | First | Second |
|---|---|---|
| v2 alone, with its score | 6.0 | |
| v3, v2 | 6.8 | 7.1 |
| v2, v4 | 5.9 | 6.9 |
| v2, v4 (`listen_review.py`) | 6.4 | 6.9 |
| v4, v2 (`listen_review.py`) | 7.0 | 7.4 |

v3 had new drums and followed the review, and still lost: its cymbal rang like iron and its drums were masked. v4
tried to repair both and added bow noise, swells and individual singers. The same file scored 5.9 to 7.1, so only
comparisons within one answer mean anything, and **the second recording won all four times**. In both orders v4 gained
+0.5 and -0.4: whether it is better than v2 is undecided. `listen_review.py` therefore asks in both orders. The reviewer also claimed that vibrato starts with the note, which the code disproves.

The final version is v6, rescored for cleared instruments and approved by the user on 2026-12-28. It has not been reviewed by
a model, so the scores above say nothing about it.

## Percussion measured from recordings

`scripts/model_drums.py` splits each hit of VSCO 2 CE into up to 24 ringing partials and noise in 24 bands. Mean
absolute difference from a loud recorded hit, over bands and instants within 50 dB of the maximum, 2026-12-27. The hits
are the ones that were measured, so this shows how well the method describes a hit, not how it generalises.

| Drum | Synthesised (3 seeds) | Another recorded take | Former hand-made drum |
|---|---|---|---|
| Bass drum | 3.3 to 3.8 dB | 1.5 dB | 11.2 dB |
| Crash cymbal | 6.3 to 7.8 dB | 5.4 dB | 17.4 dB |
| Snare | 3.7 to 3.9 dB | 1.7 dB | none |
| Timpani (two of four) | 3.4 to 5.7 dB | 3.3 and 3.7 dB | none |

Gong and anvil have one take per layer: 3.9 to 4.2 dB and 2.3 to 2.9 dB. A cap on partial amplitudes was added after these
measurements. The partials of the kettledrums lie at 1 : 1.48 : 1.93, as in the publisher's tuning within 0.8 semitones.

## Reproduce

```powershell
uv run python scripts/benchmark_functions.py speed
uv run python scripts/benchmark_functions.py fit --kind fourier_kan --signal sine   # each kind and signal
uv run python scripts/benchmark_functions.py report
uv run python scripts/benchmark_instruments.py speed
uv run python scripts/benchmark_instruments.py sweep
uv run python scripts/benchmark_instruments.py report
uv run python scripts/compare_v2.py attack   # E3; then tune, edge, final, report
uv run python scripts/compare_v3.py tune     # E4; then final, report
uv run python scripts/prepare_nsynth.py       # Phase 5 data, after downloading NSynth
uv run python scripts/compare_reed.py tune      # E5; then final, report
uv run python scripts/train.py --config configs/reed_play.yaml --out runs/reed_play  # E6
uv run python scripts/prepare_nsynth.py --instrument bass_electronic_018 --val-pitches 30 42 54 --test-pitches 36 48 60
uv run python scripts/prepare_nsynth.py --instrument keyboard_electronic_003 --val-pitches 40 60 80 --test-pitches 35 50 65 75
uv run python scripts/train.py --config configs/bass_play.yaml --out runs/bass_play  # E7
uv run python scripts/train.py --config configs/keys_play.yaml --out runs/keys_play  # E7
uv run python scripts/train_instruments.py   # E8, about 3 hours; skips finished ones
uv run python scripts/train_wideband.py   # E9: all of configs/wideband.yaml, after downloading
uv run python scripts/diagnose.py             # E4 error analysis; also --checkpoint last
```

SIREN at 3e-6 was a single extra `train.py` run outside the sweep.

## E11: the same score on recordings (2026-12-28)

`scripts/compare_samples.py` plays a score with the instruments and with the recordings they were trained on, through a plain
sampler. Notes, places, reverb, drums and the loudness of every part are the same. Song: Honeybell Quay. The user, not
blind, heard sudden peaks and unnatural places in LNAE.

**E10 had overdone the unsteadiness.** Level within held notes (30 ms windows, 0.4 to 1.6 s, slow changes of 0.3 s removed),
standard deviation in dB, mean of 14 notes at velocities 75 and 115:

| | Recording | E10 | Now |
|---|---|---|---|
| violin | 0.66 | 1.35 | 0.57 |
| viola | 0.91 | 1.11 | 0.67 |
| cello | 0.86 | 0.78 | 0.56 |
| contrabass | 0.61 | 0.77 | 0.50 |
| flute | 0.21 | 0.76 | 0.24 |
| oboe | 0.25 | 0.35 | 0.23 |
| clarinet | 0.16 | 0.32 | 0.22 |
| bassoon | 0.26 | 0.51 | 0.36 |
| alto saxophone | 0.10 | 0.51 | 0.26 |
| trumpet | 0.20 | 0.35 | 0.25 |
| trombone | 0.40 | 0.48 | 0.43 |
| horn | 0.30 | 0.49 | 0.35 |
| tuba | 0.37 | 0.44 | 0.40 |
| accordion | 0.13 | 0.27 | 0.22 |

- The cause was mostly `body` together with vibrato. `body`, `alive` and some vibrato depths are now lower in `instruments.yaml`. The
  cello was near its recording before and is now steadier than it. NSynth instruments were lowered by analogy, not measured; choirs are unchanged.
- Loudness differs from note to note about as much in the recordings as in LNAE, so that is not the cause.
- Not fixed: notes start slowly. In this song the first 60 ms lie 3.9 dB below the level at 150 to 300 ms for the violin (recordings
  1.1) and 6.3 dB for the accordion (1.8).

## E12: a choir computed from throats (2026-12-29)

The choirs used to be networks trained on four singers of VocalSet. They now come from MRI scans of men singing (CC0): cross-sections
along the airway, plane-wave resonances, a glottal source by rule. No training. This says nothing about FourierKAN: held vowels
simply have a known physical model, and words would need moving shapes and consonants.

| Vowel | F1, F2 (median of 12, computed) |
|---|---|
| a | 633, 1020 Hz |
| o | 423, 760 Hz |
| u | 325, 663 Hz |

- Size: 11 KB instead of 8.3 MB of weights. The six choirs were set to the loudness of the old ones on one 8-bar hymn.
- Third-party data per vowel do not exist here, so formants were only compared with what is usual for these vowels.
- **Set by hand:** lip length and opening (the scans end at the teeth; decisive for o and u), the broad spectral balance, women (the
  men's throats at 0.86 and 0.83 of the size), and a cap of 1.3 cm2 on the larynx tube. For a, the balance leans on the median spectrum
  published with the scans: plane waves alone left 2.3 to 3.4 kHz 15 dB too weak. For o and u it was
  adjusted while comparing broad bands with the old VocalSet choirs.
- Against the old choir in 16 bands, men on a differ by up to 6 dB; women on o and u are 5 to 17 dB weaker from 1 to 2 kHz.
- Noise between partials of men on a: -40 dB, old choir -19 dB. Computed voices may sound too clean.
- The user listened to a and found it better than expected, then had it replace the old choir after o and u were sent.
- Peak RAM of ashen_king on the CPU: 750 MB (old choirs 747 MB), 262 s with other programs running. Not measured on the GPU.
- 12 different singers cost more time than 12 copies of two: 32 s of hymn took 35 s against 27 s on the CPU,
  before harmonics were cut from 192 to 128 and the release from 1 to 0.5 s, which saves 20 to 40% of the processor time. The cut changed no
  band of the hymn by more than 1.2 dB.

## E13: Released notes that came back (2026-12-29)

Drawing the overview figure showed that the network's levels often grow again after a release. The training loss leaves out what is
unreliable or silent, so nothing holds the network there. `Performer` copied that release into every note, whatever its length.

- Counted at every second pitch and 4 velocities: notes whose level rises by more than 10 dB during the release and ends up above -30 dB of the
  held note. **884 of 1,520** before, 0 after. Trumpet, bassoon and clarinet: all. Pizzicato, violin and accordion: 8 to 13%.
- In audio, a flute B4 at velocity 50 fell from -42 to -90 dB, then returned to -42 dB 0.8 s after its end.
- Fix, without training: a release never rises, and its second half goes to zero (some oboe, clarinet and viola notes had stopped short of silence
  at -11 to -30 dB). Releases are therefore no longer the network's own beyond their first half.
- E1 to E12 did not notice this. Earlier renders, and the listening tests made with them, contain the fault. Choirs, drums and timpani do not use this path.

## Synthesisers and mixing effects (2026-12-29)

- 14 computed synthesisers and a dance kit, without data or training. Measured on a saw from C4 to A7: what lies between the harmonics is 53 to
  73 dB below them. Their `level` makes a line at velocity 80 as loud (LUFS) as the middle of six orchestral instruments.
- `examples/glass_meridian.yaml`, 86 s, 19 parts, 4,006 notes: 242 s on the CPU with 6 threads and other
  programs running, of which choir, violins and solo violin 198 s. Peak RAM 830 MB, 500 MB of them PyTorch before any work.
- The time varies with the state of the computer: the same chord part took 181 s in one render and 18 s in the next. The cause was not found;
  thread count and order of the parts were ruled out.
- The first mix had too much below 120 Hz and too little above 2 kHz; the second has 1 to 1.5 dB less and 1 to 3 dB more there. Judged by measurement only.
- The user heard the second mix as clumped and dull. Per part, in the drop: between 250 and 1000 Hz the hard kick, violins an octave below the
  lead and the reverb covered the lead (violins 5 dB above it from 500 to 1000 Hz). The limiter was not the cause (0.6 dB on average). The third mix takes these
  parts out of that range, has 9 dB less reverb between 250 and 1000 Hz, a shorter and shallower side chain on the chords and wider synthesisers.
- True peaks reached +0.9 dBFS between samples at `loudness: -9.5`, because the limiter looked at samples only. It now looks at four times
  the rate: -1.0 dBFS in the drop, -0.7 over the song (ffmpeg). As AAC at 192 kbit/s the song still reaches +0.8, so turn it down 2 dB before encoding.
- Five crackling sounds (`lnae.dsp.textures`: radio, vinyl, spark, zap, glitch) are computed too: random clicks, torn noise and stepped data. 4 s take
  0.03 s or less. They imitate no particular recording and were not compared with one. `examples/noise_lab.yaml` plays each alone and then together.
- Not solved: echo times follow the song's `tempo`, not that of a section. A compressor starts anew at the edge of a loop.

## E14. Piano, harp and mallets measured partial by partial (2026-12-29)

No network and no training: struck and plucked notes are sums of partials that each decay on their own. `lnae.datasets.modes` finds them with
ESPRIT in bands of 120 Hz (up to 14 per band, so strings that beat come out separately); what is left becomes noise per half octave. FourierKAN has no
part in this, so it says nothing about the research question. Data: VSCO 2 CE unless named, all CC0.

| | Notes, strengths | Partials | File | What the partials miss, 0.05 to 1 s: median (worst note) |
|---|---|---|---|---|
| piano | 23 pitches x 3 | 6,129 | 292 kB | -20.0 dB (-3.0) |
| harp | 22 x 1 | 2,670 | 113 kB | -21.2 dB (-12.6) |
| marimba | 10 x 1 | 600 | 39 kB | -24.7 dB (-13.0) |
| xylophone | 8 x 1 | 480 | 32 kB | -16.0 dB (-9.9) |
| glockenspiel | 6 x 1 | 360 | 25 kB | -11.8 dB (-8.6) |
| vibraphone (VCSL) | 11 x 3 | 1,568 | 109 kB | -23.6 dB (-11.2) |
| steelguitar (Meta Open Sound) | 45 x 3 | 16,073 | 665 kB | -29.4 dB (-10.7) |
| cleanguitar (FreePats) | 20 x 1 to 2, up to 4 takes each | 9,990 | 493 kB | -35.9 dB (-11.3) |
| fingerbass (Meta Open Sound) | 28 x 1 | 1,545 | 98 kB | -34.9 dB (-20.4) |
| pickbass (Meta Open Sound) | 28 x 1 | 3,012 | 134 kB | -32.1 dB (-17.1) |

- The error compares waveforms sample by sample, on the notes that were measured. It says nothing about pitches in between, which are retuned by up to 2
  semitones (piano) or 3.5 (mallets).
- Level per half octave of seven played piano notes against their recordings: within 0.4 to 2.8 dB on average from 50 ms on, 2 to 6 dB in the first 3 ms.
- A first version was up to 24 dB too loud in the first 8 ms, because fast partials grow without limit when followed back to the stroke. Each band now
  rises as recorded.
- The five highest piano pitches are the weakest: their fit misses up to -3 dB, and the instrument itself is 30 to 60 cents sharp there. The player
  corrects all but 10 cents.
- Speed: about 10 ms per short note on the CPU (4 threads). `examples/window_seat.yaml`, 54 s with 7 parts: 31 s, 25 of them violins; peak RAM 721 MB.
- Guitars, basses and vibraphone (`even: true`): their sets say that levels do not tell strength, so neighbours were made alike and softness follows
  (velocity)^1.5. The basses have one strength; velocity changes only their level and brightness. Played pitch within 20 cents, checked every 4 semitones.
- The distorted guitar is the clean one through a computed amplifier (`drive`, `amp`); palm mute is extra decay, not recorded. Slides, bends and
  hammer-ons are missing. `examples/paper_comet.yaml`, 57 s with 12 parts and 2,312 notes: 40 s, peak RAM 751 MB.
- Not modelled: strings that resonate with others, the noise of pedal and dampers, half pedal. Listening open.

## E15. The violin trained longer, and how its notes start (2026-12-29)

The violin of E9 went on from step 15,000 to 30,000 (43.6 minutes with another program on the GPU). The learning rate restarted at half its first value and fell
to zero, so this is not the same as the 30,000 steps in one run of the other instruments. One seed; 17 notes, all seen in training.

| | Harmonics | Energy distance (estimates) | Error of the first 100 ms |
|---|---|---|---|
| 15,000 steps | 2.55 dB | 0.352 (0.202) | 0.0180 |
| 30,000 steps | 2.22 dB | 0.333 (0.202) | 0.0121 |

It was worse than before until about step 25,000. The gain is small; whether it is heard is open.

**Slow starts do not come from the network** (correcting E10). Median time until a note is within 3 dB of its level at 0.5 to 1 s, 46 notes:

| Velocity | Recording | Network, 15,000 steps | Played with vibrato, swell and the rest | With `quick: 1`, 30,000 steps |
|---|---|---|---|---|
| 35 | 355 ms | 363 | 389 | 286 |
| 75 | 321 | 310 | 365 | 278 |
| 115 | 139 | 155 | 258 | 254 |

Soft single notes were recorded swelling in, and melodies are mostly written at 70 to 100. `quick` runs through the start of a soft note faster, until it
rises like the loudest: at velocity 75 the level after 60 ms goes from -13.8 to -7.0 dB. This leaves the recordings on purpose. It is off unless a score asks for it.
`swell` still makes held notes grow towards their middle, which is most of what remains at 254 ms.

## E16. Why held notes sounded electronic: partials that move as one (2026-12-29)

The user still heard "a strong electronic feel" after E15. The same held notes (0.8 to 2.8 s) went through one analyser at every stage. Violin, 14 notes, medians:

| | Recording | Its own analysis, resynthesised | Network | Played before | Played now |
|---|---|---|---|---|---|
| Partials, 4 to 9 Hz, dB | 1.02 | 1.00 | 0.19 | 0.46 | 0.98 |
| of that all partials together | 0.09 | 0.09 | 0.11 | 0.56 | 0.21 |
| Partials, 9 to 30 Hz, dB | 0.70 | 0.68 | 0.17 | 0.22 | 0.81 |
| Whole level, 4 to 30 Hz, dB | 0.59 | 0.58 | 0.09 | 0.40 | 0.54 |

- **Harmonics plus noise are enough**: resynthesis equals the recording in every number here. What is missing is lost in the network, which
  averages over what it cannot know, and in `Performer`, which moved all partials together.
- In the violin 57% and in the cello 72% of the motion at 4 to 9 Hz follows the vibrato, at 0.14 and 0.13 dB per cent (median partial). E11 had set 0.04 to stop
  the whole level from swaying; the sway came from what the partials did together.
- `lnae.training.motion` measures the missing motion for 14 instruments (standard deviation per partial in four bands, the common share, dB per cent). `publish_weights.py --motion`
  stores it in the weights, `motion: 1.0` in `instruments.yaml` uses it. It is drawn anew for every note; no recording is kept.
- At 4 to 9 Hz, recording and now: flute 0.89 / 0.76, oboe 0.50 / 0.58, clarinet 1.23 / 0.72, trumpet 0.30 / 0.38, trombone 0.35 / 0.35, horn 0.39 / 0.42, contrabass 0.83 / 0.55.
  Still short: cello 1.88 / 1.07, viola 1.70 / 1.18. Slightly too much: bassoon 0.22 / 0.37, alto saxophone 0.19 / 0.33. The tuba's recordings could not be measured this way.
- Whole level at 4 to 30 Hz over a third of all notes, recording and now: violin 0.60 / 0.69 dB, cello 0.77 / 0.75, viola 0.78 / 0.74, flute 0.18 / 0.22, oboe 0.15 / 0.23,
  clarinet 0.17 / 0.24, trumpet 0.15 / 0.22, horn 0.10 / 0.18, contrabass 0.36 / 0.41. Winds are played with vibrato, their recordings have hardly any.
- A first version smoothed the sizes over neighbouring partials, which made the strong fundamental of flute and clarinet sway. Clarinet and contrabass still
  swayed twice as much as recorded and use `motion` 0.5 and 0.6.
- The violin's vibrato went from 11 to 9 cents (4 to 9 Hz: 5.0 cents, recorded 5.2) and its swell from 2 to 1 dB.
- Not measured: note joints, bow changes, choirs and NSynth instruments. The user then named the short strings as the most electronic: E17.

## E17. Short bow strokes: one voice cannot be a section (2026-12-29)

The user heard the short strokes (`spiccato44`) as electronic and asked whether the recordings were at fault. They are not. 22 strokes, medians:

| | Recording | Its own analysis, resynthesised | Network | Played before | Measured partials |
|---|---|---|---|---|---|
| Energy between the harmonics, dB | -11.3 | -14.1 | -14.2 | -13.8 | -11.2 |

- VSCO 2 recorded sections, several players in stereo (one player for the basses). Their pitches differ a little, so every harmonic is a bundle of lines.
  One oscillator per harmonic makes a single thin line, already before any network learns it, and in mono. More training could not have helped;
  neither can FourierKAN or any baseline, since all share this synthesis. This limits every ensemble recording, not only strokes.
- Now the strokes are measured like the piano (E14), 300 partials each: 80 strokes, 865 kB, error -14.5 dB from 0.05 to 1 s (worst -7.3, two hardly in tune).
  That is worse than for the guitars, because a bow pushes for about 0.1 s and is not a free decay. Finer time steps (`FINE`) follow the rise.
- Level per half octave above 350 Hz against the recordings: mostly within 1 dB up to 0.2 s, up to 2.3 dB from 0.2 to 0.4 s and up to 4.3 dB too loud after 0.4 s. The first 10 ms are 1 to 3 dB too loud,
  and between the partials there is up to 3.4 dB too much noise. Below 90 Hz violins have up to 10 dB too much rumble, far below the notes.
- Four bars of a fast tutti: side against mid -4.3 dB before (four players spread by `players`), -0.7 now, -0.7 with the recordings themselves.
- `near: 3` lets strokes up to three semitones away take turns, 4 to 6 instead of 2 for a repeated note.
- `players` does nothing for these strokes any more, and all songs that use them change. Listening open.

**Plucked sections** (`pizzicato44`) had the same fault and are measured the same way: 80 plucks, 15,183 partials, 705 kB, error -15.4 dB (worst -5.6, a soft contrabass E).
Energy between the harmonics, 19 plucks: recording -9.1 dB, played before -11.6, now -9.7. From 0.05 s on, levels above 180 Hz are mostly within 1 dB of the recordings, at worst 2.5 dB off.
Side against mid, before / now / recordings: chords with bass -6.6 / -6.1 / -7.8 dB, slow solo -6.5 / -3.8 / -4.5; the new one is a little too wide.
All partials began in the same instant, which put 2 to 9 dB too much above 350 Hz into the first 5 ms. Both sections now fade in over 2 ms (`SOFT_START`);
4 and 8 ms took too much away. Remaining: -4 to +3 dB per band in the first 5 ms.
