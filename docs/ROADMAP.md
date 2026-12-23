# Roadmap

| Phase | Content | Status |
|---|---|---|
| 0 | Environment, structure, documentation | Done |
| 1 | Differentiable DSP engine | Done |
| 2 | FourierKAN, MLP and SIREN; function approximation | Done |
| 3 | Synthetic instrument dataset | Done |
| 4 | Neural instrument training | 10,000-step comparison done; noise bias and listening test open |
| 5 | One real instrument (NSynth is the candidate) | Needs download approval and a license check |
| 6 | MIDI performance: polyphony, legato, several instruments | Not started |
| 7 | Real-time C++/CUDA inference | Not started |
| 8 | Multitrack mixing, then GUI or VST | Out of scope for now |
| 9 | Vocals and LLM composition | Out of scope for now |

Phase 3 was missing from the written brief. It follows the project's planning notes: 36
pitches x 8 velocities x 4 durations.

## Next milestone: close Phase 4

The numeric targets are met on unseen pitches by all three models over 3 seeds: harmonic error
below 1 dB and envelope error below 0.01 ([E3](EXPERIMENTS.md)). FourierKAN matches neither
SIREN's accuracy nor its consistency at an unseen velocity. Still open:

1. **Listen** to `runs/instrument_v2/audio/`: is the attack audible, do the models differ?
2. **Noise level.** The loss makes noise 3 dB too quiet. Compare noise energy per band instead
   of individual STFT bins, for all models.
3. **Settle the ranking.** Widen the grids past their edges, give the MLP an equal number of
   tuning runs, hold out a validation velocity, then repeat the nine 10,000-step runs (about an
   hour last time). **Needs approval.**

If FourierKAN still loses, carry the best model into Phase 5. The engine does not depend on
which network wins.

## Later

- Methods A and B, for comparison with C.
- A Fourier-feature MLP baseline.
- Smooth fade for harmonics crossing Nyquist, before pitch bends or vibrato.
- Inharmonic partials, before piano.
