# LNAE working notes

Research project: a local, modular neural audio engine. The question is whether FourierKAN
represents instrument timbre efficiently. **Never assume it does**; results so far are in
`docs/EXPERIMENTS.md`.

## Commands

```
uv sync                                            # environment (Python 3.11, torch cu126)
.venv/Scripts/python scripts/check_environment.py  # must print RESULT: OK
.venv/Scripts/python -m pytest -q
```

Test files are independent; run them in parallel processes when time matters.
Other scripts: `dsp_demo`, `benchmark_functions`, `generate_dataset`, `train`,
`benchmark_instruments` (E2), `compare_samples` (E11), `compare_v2` (E3), `compare_v3` (E4, current
best settings), `diagnose`, `survey_nsynth`, `prepare_nsynth`, `compare_reed` (E5), `train_instruments` (E8), `train_wideband` (E9), `render`, `export_game`, `listen_review`, `render_song`, `publish_weights`, `measure_throats` (E12), `measure_memory`, `play_midi`, `mcp_server` (docs/LLM.md), `setup_mcp` (docs/install-mcp.md), `draw_overview`, `model_struck` (E14). Each has `--help`.

## Constraints

- RTX 2070 SUPER (8 GB), 32 GB RAM, 100 GB storage budget. Sound is made and trained locally.
- Composition may use LLM apps the user already subscribes to, through the MCP server. No paid APIs.
- Ask before downloading any dataset and before any training run beyond a short benchmark.
- Never let non-commercial data into a commercial checkpoint. `check_purpose` enforces it;
  record every dataset in `docs/DATA_LICENSES.md`.
- Out of scope for now: GUI, VST, vocals, fine-tuning an LLM.

## Rules that are easy to break

- LNAE stays light-weight: small models, few dependencies, low peak memory. Never hold every note, player or part at once;
  add each to a sum (`_Mix`, `Mixer`). Check changes to playing or mixing with `measure_memory.py`.
- `mcp_server.py` may write only protocol messages to stdout.
- `lnae.dsp` must not import from `lnae.models`. Networks predict control-rate parameters;
  only the DSP engine makes audio.
- Phase is in cycles, FP32, accumulated with `wrapped_cumsum`. A plain cumsum drifts, and
  harmonic k multiplies the drift by k.
- Never normalise a note's level (`master` sets one gain per finished song). `write_wav` warns on clipping; fix the synthesis gain.
- Control frames are fence posts: F frames make (F - 1) * hop samples, and adjacent blocks
  share a frame.
- Batches and noise are functions of (seed, step). Resume and model comparisons rely on it.
- Split data by pitch and velocity, never by duration: that leaks (see `plan_notes`).
- Use `spectral_loss: energy_distance`. Plain MR-STFT rewards noise that is too quiet, so
  MR-STFT below the true-parameter reference is not better than perfect.
- Run at most two trainings at once: when VRAM fills up, Windows pages it and runs stall.
  `compare_v3.py --parallel 2` resumes interrupted runs.
- The user works on this computer meanwhile: keep the limits of `train_wideband.py` (`lnae.training.sharing`).
- `listen_review.py` sends recordings to OpenAI. Ask the user before sending a song they have not approved.
- NSynth notes are all held 3 s: other lengths are outside the training data. Play notes through
  `Performer`, never `model.predict` with another note-off.
- Songs play `weights/`, not `runs/`. After training, `publish_weights.py NAME` copies the weights there, or to `research/weights/` if the data forbids selling; those stay out of Git. Never commit recordings of real instruments or voices; `demos/` holds only music made by LNAE.
- `instruments.yaml` holds only instruments cleared for commercial use; the others go to `research/instruments.yaml` and need
  `purpose: research` in the score. Nothing outside `research/` may depend on it. Code is MIT; weights follow their recordings.
- After training a held instrument, `publish_weights.py` also measures how its partials move; set `motion: 1.0` (E16). Partials that move together sound electronic.
- An instrument enters either list only within the limits of E8, or if the user approves it by ear. Set its `level` there.
- `lnae.datasets.wideband` data is evened out: play it with `dynamics: 2.0`, and singers with `extra` vowels. The listed choirs are computed instead (`lnae.models.vocal_tract`); keep VocalSet out of `weights/`.
- Effects and synths are computed part by part (`apply_effects`); keep it so that only one part is in memory. Echo times follow the song's `tempo`, not that of a section.
- Struck and plucked instruments (`struck: true`) are measured by `model_struck.py` from `configs/struck.yaml`, not trained; `weights/` gets partials only, never waveforms.
- One oscillator per harmonic makes a single player. Recordings of sections belong in `configs/struck.yaml` if short (E17); never publish `spiccato44` or `pizzicato44` from `runs/`.
- `all_notes: true` leaves nothing held out. Never report its scores as generalisation.
- Targets of recorded notes are estimates. Respect `Batch.reliable`, use `fft_sizes` of 512 and
  up, and never call the resynthesis score a floor.
- Baselines must match FourierKAN's parameter count, data, splits and learning-rate search.
- Time GPU work alone, and record `gpu_load()` with it. Other programs often use this GPU.
- Report numbers that were measured, with their conditions, including the unfavourable ones.
- `README.md` (Korean) is the original; make every change in `README.en.md`, `README.ja.md` and `README.zh.md` too. The same holds for `docs/install-mcp*.md`.
- `scripts/draw_overview.py` draws `docs/figures/` from the cello weights; run it again when the models change.
