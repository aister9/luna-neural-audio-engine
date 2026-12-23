# Roadmap

| Phase | Content | Status |
|---|---|---|
| 0 | Environment, structure, documentation | Done |
| 1 | Differentiable DSP engine | Done |
| 2 | FourierKAN, MLP and SIREN; function approximation | Done |
| 3 | Synthetic instrument dataset | Done |
| 4 | Neural instrument training | Pipeline and 1,000-step benchmark done; full training needs approval |
| 5 | One real instrument (NSynth is the candidate) | Needs download approval and a license check |
| 6 | MIDI performance: polyphony, legato, several instruments | Not started |
| 7 | Real-time C++/CUDA inference | Not started |
| 8 | Multitrack mixing, then GUI or VST | Out of scope for now |
| 9 | Vocals and LLM composition | Out of scope for now |

Phase 3 was missing from the written brief. It follows the project's planning notes: 36
pitches x 8 velocities x 4 durations.

## Next milestone: finish Phase 4

Question: is FourierKAN's deficit fundamental, or a matter of training length and setup?

1. **Attack.** Segments start uniformly at random, so few contain an attack. Sample more
   note onsets, for all models.
2. **FourierKAN smoothness.** Try orders 4 and 8 and a steeper initial coefficient decay
   against the loudness flutter. Give SIREN's omega an equal search.
3. **Longer runs.** 10,000 steps, 3 models, 3 seeds: about 45 minutes of GPU time when the
   GPU is otherwise idle, up to about 2 hours when it is not. **Needs approval.**
4. **Listen** to reference and reconstruction side by side.

Done when, on unseen pitches, at least one model has harmonic error below 1 dB, envelope error
below 0.01 and an audible attack, and the FourierKAN question has an answer over 3 seeds.

If FourierKAN still loses, record that and carry the best model into Phase 5. The engine does
not depend on which network wins.

## Later

- Methods A and B, for comparison with C.
- A Fourier-feature MLP baseline.
- Smooth fade for harmonics crossing Nyquist, before pitch bends or vibrato.
- Inharmonic partials, before piano.
