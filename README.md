# Luna Neural Audio Engine (LNAE)

A local, modular neural audio synthesis engine. Each instrument is a small learned function
that turns note controls into synthesis parameters, and a shared differentiable DSP engine
turns those into sound. Composition, instrument, performance and mixing stay separate.

The research question is whether Fourier-based Kolmogorov-Arnold Networks (FourierKAN)
represent instrument timbre efficiently compared with MLP and SIREN networks of the same
size. Current answers, including the unfavourable ones: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Setup

Needs Windows, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). uv installs Python 3.11
and the CUDA 12.6 build of PyTorch (about 4 GB on disk).

```powershell
uv sync
uv run python scripts/check_environment.py
uv run pytest -q
```

## Use

```powershell
uv run python scripts/dsp_demo.py                     # demo WAVs, no neural network
uv run python scripts/generate_dataset.py             # synthetic instrument, 73 MB
uv run python scripts/train.py --steps 1000 --out runs/my_instrument
uv run python scripts/render.py runs/my_instrument/best.pt --pitch 60 --velocity 100
```

With the recorded reed trained (`configs/reed_play.yaml`), play any MIDI file on it:

```powershell
uv run python scripts/play_midi.py examples/ode_to_joy.mid   # writes runs/songs/ode_to_joy.wav
```

Add `--resume` to `train.py`, with a larger `--steps`, to continue a run. To reproduce the
comparisons, use `scripts/benchmark_functions.py`, `scripts/benchmark_instruments.py` and
`scripts/compare_v3.py`.
Generated files go to `data/` and `runs/`, which Git ignores.

An LLM app can write and render songs through the local MCP server: see [docs/LLM.md](docs/LLM.md).

## Documents

- [Architecture](docs/ARCHITECTURE.md)
- [Composing with an LLM](docs/LLM.md)
- [Roadmap](docs/ROADMAP.md)
- [Experiments and measurements](docs/EXPERIMENTS.md)
- [Data provenance and licenses](docs/DATA_LICENSES.md)
- [References](docs/REFERENCES.md)
