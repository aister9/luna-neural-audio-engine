# Roadmap

The goal is finished instrumental music for games. What that still needs, in order, is in
[GAME_MUSIC.md](GAME_MUSIC.md) (Korean).

| Phase | Content | Status |
|---|---|---|
| 0 | Environment, structure, documentation | Done |
| 1 | Differentiable DSP engine | Done |
| 2 | FourierKAN, MLP and SIREN; function approximation | Done |
| 3 | Synthetic instrument dataset | Done |
| 4 | Neural instrument training | Done except the listening test; MLP best (E4) |
| 5 | One real instrument (NSynth is the candidate) | First playable reed (E6); listening open |
| 6 | MIDI performance: polyphony, legato, several instruments | Polyphony, legato, vibrato, drift and 22 instruments work (E8) |
| 7 | Real-time C++/CUDA inference | Not started |
| 8 | Multitrack mixing, then GUI or VST | Out of scope for now |
| 9 | LLM composition | Text scores, checker and MCP server work; no app connected yet |
| 10 | Vocals | Later, after the engine sounds good |

Phase 3 was missing from the written brief. It follows the project's planning notes: 36
pitches x 8 velocities x 4 durations.

## Phase 4 result

All three models meet the numeric targets on unseen pitches over 3 seeds: harmonic error below
1 dB and mean attack error below 0.02. Mean envelope error is below 0.01 for FourierKAN and the
MLP, but 0.012 for SIREN in E4. **FourierKAN showed no overall advantage**; the MLP is best in E4
([details](EXPERIMENTS.md)).

Still open: **listen** to `runs/instrument_v3/audio/`. Is the attack audible, do they differ?

## Next milestone: Phase 5, one real instrument

1. Data. NSynth validation and test are downloaded, research use only
   ([notes](DATA_LICENSES.md)). Instrument: `reed_acoustic_011`, 215 notes, pitches
   35-77. All five velocities are different recordings, brightness rises steadily with velocity,
   the pitch is steady and nothing clips. `brass_acoustic_016` is the runner-up.
   - Its velocity changes tone, **not loudness**. The model can learn only tone from it; a
     loudness curve has to be added at performance time.
   - Every note is held 3 s, so other note lengths cannot be verified.
2. Done: all three models were compared, because real timbre may be less smooth. It is.
3. Done: targets are estimated from audio and checked on synthetic notes.
   Compared in E5: FourierKAN reproduces trained notes best; on unseen notes no model beats a
   blend of neighbours overall.
   E6: noise bands are supervised with the estimates, and FourierKAN is trained on all 214 notes
   (`configs/reed_play.yaml`).
   The slow release of short notes is fixed in `Performer`, and `play_midi.py` plays MIDI files.
   Next: listen to `runs/songs/ode_to_joy.wav`.
4. Hold out velocities as well as pitches. That is where the models differed most.

## Towards complete songs

The user decided on 2026-12-24 to delegate composition to frontier LLMs through existing
subscriptions (MCP), not to paid APIs or a fine-tuned model. Order:

1. Text score, checker, MCP server ([docs](LLM.md)). Done.
2. Bass, electric piano (E7) and a synthesised drum kit. Done; listening open.
   E8 adds 18 more. The piano is measured partial by partial (E14); high strings fit the engine poorly.
3. Stereo, reverb and mastering: done, listening open. Songs and drums are 44.1 kHz. E9 trains
   44.1 kHz instruments; the other NSynth instruments should be replaced step by step.
4. Performance by rules: legato, vibrato, drift, strums, chord names. Done, listening open.
   Learned performance (timing, dynamics) comes next. The first candidate for training a small model.
5. Vocals. E12 computes choirs on three vowels from the throats of twelve men. Next: throats of women, then consonants and words.

Fine-tune for composition only if a blind comparison shows that prompting is not enough.

## Later

- Methods A and B, for comparison with C.
- A Fourier-feature MLP baseline.
- Slides, bends and hammer-ons for guitars and basses; nylon guitar.
