# Architecture

![From score to WAV](figures/overview-pipeline.svg)

The scheme below uses the sizes of the research models at 16 kHz. The instruments that songs use run at 44.1 kHz with 252 control
frames a second, 128 harmonics and 65 noise bands.

```
NoteSegment (pitch, velocity, note-off time, start frame)
    |  controls(): time, pitch, velocity, time since release      250 Hz
    v
control network: FourierKAN | MLP | SIREN                         lnae.models
    |  SynthParams: 64 harmonic amplitudes, envelope, 33 noise bands
    v
synthesize(): additive oscillators + filtered noise               lnae.dsp
    v
waveform                                                          16 kHz
```

The network never sees audio rate: one second of sound needs 251 evaluations, not 16,000.

## Modules

| Module | Responsibility |
|---|---|
| `lnae.dsp` | Oscillators, ADSR, interpolation, noise, `synthesize`, drums, synthesisers, effects, mixing. No learned parts. |
| `lnae.models` | Control networks, parameter matching, `HarmonicNoiseInstrument`. |
| `lnae.datasets` | Test signals, synthetic instrument, splits, license provenance. |
| `lnae.training` | Losses, metrics, trainer, speed probes. |
| `lnae.performance` | MIDI reader, and `Performer`: notes of any length, mixed. |
| `lnae.composition` | Text score, checker, `Studio` (renders songs), MCP server. |
| `lnae.audio` | WAV I/O and plots. |
| `lnae.environment`, `lnae.config` | Environment check; strict YAML to dataclasses. |

## DSP engine

- **Phase.** Measured in cycles, FP32. `wrapped_cumsum` sums in chunks of 64 and wraps at
  every level, so values stay small and error does not grow with note length. What remains
  is FP32 rounding of `f / sample_rate`: a constant detune of about 1e-7 relative.
- **Streaming.** `synthesize` returns a `SynthState` (phase and noise-filter tail). Passing
  it on makes blocks identical to one long render.
- **Aliasing.** Harmonics at or above Nyquist are muted per sample. The cut is hard, so a
  harmonic gliding across Nyquist switches on or off abruptly.
- **Noise.** One linear-phase FIR per control frame; 33 bands delay noise by 32 samples (2 ms).
- **Rates.** Any sample rate that is a multiple of the control rate. 44.1 kHz therefore
  needs a control rate such as 252 or 300, not 250.
- **Level.** Notes are never normalised; only a finished song is (see Performance).

## Models

`FourierKANLayer` computes `cos(kx), sin(kx)` once per input and aggregates with one matrix
product, so memory scales with `in * 2K`, not `out * in * K`. Choices that are ours, not
from a paper:

- coefficients start with standard deviation proportional to 1/k, for a smooth start with
  unit output variance;
- inputs map to [-pi/2, pi/2], half a period, because a full period would force the first
  and last input value to give the same output;
- no activation or normalisation between layers.

`build_matched` picks the MLP or SIREN width whose parameter count is nearest.

## Recorded instruments

`prepare_nsynth.py` analyses each note once and stores pitch track, envelope, harmonics, noise
and a reliability mask. `RecordedDataset` serves them through the same interface as the synthetic
`NoteDataset`, so the trainer and metrics are shared. Level is divided into an envelope that peaks
at 1 and harmonics that keep the recorded amplitude; nothing is normalised.

## Memory

Playing keeps sums, not sounds. A note is synthesised in blocks of 0.25 s on the CPU and 4 s on the GPU, which is idle
between short blocks, without the harmonics that stay above Nyquist; `_Mix` adds it to its part, `Mixer` adds the part to the song, and both are thrown away. Filters, reverb,
resampling, loudness and WAV writing work in stretches. An export still holds one copy of the song per layer.

## Performance

`scripts/play_midi.py song.mid` -> `read_midi` -> `Performer.perform` -> one stereo WAV.

- **Length.** NSynth notes are all held 3 s, so the network is only asked about that note. Shorter
  notes stop early and use its learned fade, per harmonic, which never rises and ends in silence (E13); longer notes freeze at 3 s, or keep
  fading if the instrument `decays`.
- **Loudness.** The reed's recordings change tone but not level with velocity, so the script adds
  `(velocity / 127) ** 2`. Use `--dynamics 0` for the synthetic instrument, which has its own.
- **Range.** Notes outside the recorded pitches get the nearest recorded tone at their own pitch.
- **Mix** (`lnae.dsp.mixing`). Each part has a pan position, a reverb level and a low cut; all share
  one synthetic stereo room. `instruments.yaml` holds the defaults and scores can override pan,
  reverb and room time. Drums have fixed places in the stereo image.
- **Master.** One gain for the whole song brings its loudest 3 s to -14 dB RMS, then a limiter turns
  down only peaks above -1 dB. Balance between notes, parts and sections stays as written.
- **Struck and plucked instruments** (`lnae.dsp.struck`). Every recorded note is a table of partials with their own frequency, decay and
  phase per side, plus noise per half octave. The nearest note is retuned and its colour moved between the recorded strengths. A partial is a
  power of one complex number, so a block of 512 samples is one matrix product. Short strokes and plucks of string sections (`spiccato44`, `pizzicato44`) are played this way too: several
  players are several lines per harmonic, which one oscillator per harmonic cannot be (E17).
- **Synthesisers** (`lnae.dsp.synths`). A table of one period is drawn for every control frame with the filter already
  applied to its harmonics, so sweeps are cheap and nothing folds back. Settings are `PATCHES`; `synth:` in `instruments.yaml` names one.
- **Effects** (`lnae.dsp.effects`) work on one part before it is added to the sum: drive (at four times the rate), equaliser,
  compressor, chorus, moving cut-offs, volume, width, echo, side chain. The side chain reads the kicks from the score, not
  from audio, so no second part has to be in memory. `glue` and `loudness` are one gain curve for the whole song, so layers still add up.
- **Drums.** `lnae.dsp.drums` synthesises 16 drums from tuned decays and shaped noise. They are
  neither learned nor recorded. `bassdrum` and three taikos have the modes of a round membrane, excited
  differently by every hit, and the crash excites other modes each time; the kick and toms repeat exactly. `DrumKit` maps General MIDI notes to them.
- **Expression.** `Style` holds legato, vibrato, drift and variation; all zero plays notes exactly as
  learned. A slurred phrase is one synthesis with continuous phase: the pitch glides and the learned levels
  crossfade in 50 ms, and later notes skip the first 120 ms. Random parts depend only on the seed.
- **Unsteadiness.** Per instrument in `instruments.yaml`, sized from recordings (E10): `jitter` (fast pitch), `alive` (each partial
  wanders alone), `body` (vibrato moves partials through resonances at made-up places), `scoop` (starts off pitch), `stroke`
  (another colour per note, same loudness).
- **Noise repair.** `lnae.training.repair` measures noise bands that ran away in training; `publish_weights.py` stores the
  correction in the checkpoint as `noise_repair`. The network's weights are untouched.
- **Chord names.** `lnae.composition.chords` picks the inversion that moves least from the chord before.
- **Sections and choirs.** `players` renders every part several times with other tuning, timing, vibrato depth
  and speed, brightness and body size, spread in stereo. Several checkpoints share the players.
- **Computed choirs.** `lnae.models.vocal_tract` has no weights. It turns measured throat shapes into resonances, adds a glottal source by
  rule and predicts the same control-rate parameters as a network. Each of the 12 singers is another throat, vibrato moves the partials along its
  true resonances, and only one singer is in memory at a time. `scripts/measure_throats.py` made the shapes.
- **Sample rates.** Songs are 44.1 kHz; `resample` lifts instruments that run at 16 kHz.
- **Game export.** `lnae.composition.game` renders the intro and one pass of the loop apart and lays passes over
  each other's ringing end. The loop point lies where everything older has died away (60 dB), so one pass equals the
  next. One gain curve, taken from the full mix, serves all layers, so they add up to it.
- **Film sync.** `sync` in a score pins beats to seconds; the tempo is linear between them. In
  `research/examples/astral_bloom.yaml` all 16 hits land within 5 ms of the picture.
- **Several instruments.** Scores choose one per part from `instruments.yaml`, whose recordings allow
  commercial use; `purpose: research` adds those of `research/instruments.yaml`. `drums` is built in.
  `play_midi.py` plays every channel except drums on one instrument.
- **Not supported.** Pitch bend, volume and expression controllers, legato.

## Instruments and research methods

`NeuralInstrument.forward(notes, noise) -> audio` is the contract for every method:

- **C, harmonic + noise DSP:** implemented as `HarmonicNoiseInstrument`.
- **A, direct waveform** and **B, spectral coefficients + inverse STFT:** not implemented;
  each would be another subclass.

One checkpoint is one instrument. It holds the weights, configuration, synthesis settings
and data provenance, so `load_instrument(path)` needs nothing else.

Time and time-since-release fully determine the note's state, and a segment's starting
phase is computed from its start frame. Training can therefore cut a segment anywhere in a
note.

With `time_warp` set (`configs/instrument_v2.yaml`), the network sees `log1p(time / time_warp)`
instead of time, which gives the attack more of the input range. Time since release stays linear.
