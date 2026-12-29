# Luna Neural Audio Engine (LNAE)

[한국어](README.md) | **English** | [日本語](README.ja.md) | [简体中文](README.zh.md)

A local music engine that plays written scores on **neural instruments trained for this project**. The goal: describe a
scene to an LLM, and get instrumental music that can go straight into a game, made on your own computer.

- **Lightweight.** One instrument is about 2 MB, and a song of 70-odd seconds needs at most about 750 MB of RAM on the
  CPU alone. No recordings are played back; every note is synthesised anew. [Measurements](#how-light-is-it)
- **33 instruments** plus drums and timpani: piano, guitars, basses, harp, mallets, strings, woodwinds, brass, accordion, and choirs that sing vowels. All
  together they take 32 MB, and the recordings they learned from allow commercial use.
- **14 synthesizers**, **5 noises** (radio static, old record, sparks, electric shock, glitch), a dance drum kit and mixing effects: EQ, compressor, drive, delay, side chain and automation. The
  synthesizers are computed, without recordings or networks, so they need no credit.
- **Free.** The code is under the MIT license, and the instruments only ask for credit. [Details](#license)
- **Game-ready output.** Seamless loops, one file per layer, bar positions (`cues.json`), and credits (`CREDITS.txt`).
- **An LLM composes.** Connect an LLM app you already subscribe to [over MCP](#install-with-an-agent-and-connect-mcp). No paid API is needed.

This is still research. Solo strings and choirs sometimes sound like a synthesizer, and there are no vocals with lyrics.

**This is a personal, self-funded project.** It is not connected to any school, company or research grant.

## Listen

Press play to listen right on this page. Each video is one picture with the song. LNAE synthesised every instrument
you hear; no recording is played back. The scores are in this repository too.

If there is no sound, unmute the player; if a video does not play, reload the page. If you see no player, download the
original MP4 linked next to each song.

**Velvet Gloves at Midnight** · a museum at midnight, jazz noir · [score](examples/velvet_gloves.yaml) · [original MP4](demos/velvet_gloves.mp4)

https://github.com/user-attachments/assets/97c2d9a4-edc4-4422-82c2-38b182115027

**Blackwater Gambit** · a pirate chase in a storm · [score](examples/blackwater_gambit.yaml) · [original MP4](demos/blackwater_gambit.mp4)

https://github.com/user-attachments/assets/1b850f1e-892b-4935-b7f9-83941ff0fefa

**Honeybell Quay** · a harbour town of bells · [score](examples/honeybell_quay.yaml) · [original MP4](demos/honeybell_quay.mp4)

https://github.com/user-attachments/assets/7df5a899-46db-4343-95ba-276e1988a9da

Composed by Gemini (the first two) and Claude (the last). Pictures by Codex. Recordings the instruments learned from: TinySOL (CC BY 4.0), VSCO 2 CE (CC0). The choirs are computed from MRI scans of singers (CC0), without recordings.

## Install with an agent and connect MCP

Send this to an agent that can run commands on your computer, such as Codex or Claude Code.

> Install https://github.com/aister9/luna-neural-audio-engine and connect its MCP server to the agent I am using now. Follow docs/install-mcp.en.md in the repository, keep my existing settings, and confirm that a `score_guide` call works.

Then ask for a song in a new conversation. The agent writes the score, checks it and plays it.

> Use lnae to write a piece of about one minute for a town on a rainy night. Let the accordion play the theme, and make it loop for a game.

Songs are saved as WAV files in `runs/songs/` in the repository. The LLM cannot hear them, so listen and say what to
change, such as "make the choir louder" or "make the middle quieter".

### Install by hand

You need Windows, [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 5 GB of free disk space. uv installs Python for you.
LNAE also plays without a GPU, only more slowly. The trained instruments are in the repository, so there is nothing else to download.

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

With PyTorch, the installation takes about 4 GB on disk.

```powershell
uv sync --no-dev --no-editable
```

Run the one command for your app. It checks that the server works, then connects it. It never overwrites an existing setting.

| App | Command |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop, ChatGPT desktop, Antigravity | Add the output of `.venv\Scripts\python scripts/setup_mcp.py json` [to the app's settings](docs/install-mcp.en.md#3-connect-an-app) |
| Only check, connect nothing | `.venv\Scripts\python scripts/setup_mcp.py check` |

Reopen the app and you will see five `lnae` tools.

| Tool | What it does |
|---|---|
| `score_guide` | The score format and the list of instruments |
| `style_guide` | How to write game music: boss fights, towns, dungeons and more |
| `check_score` | Finds errors in a score before it is played |
| `render_song` | Plays the song and saves it as WAV |
| `export_for_game` | Exports loops and one file per layer |

## Usage

### Make a song from a score

```powershell
.venv\Scripts\python scripts/render_song.py examples/string_drive.yaml
```

This writes a WAV file to `runs/songs/`. Nothing is overwritten; the number goes up instead. There are more scores in [examples/](examples).
A score is a YAML file like this.

```yaml
title: Small Example
tempo: 100
beats_per_bar: 4
parts:
  melody: {instrument: flute44, volume: 0.9}
  bass: {instrument: contrabass44, volume: 0.8}
sections:
  A:
    bars: 2
    melody: "E5:1@80 G5:1@85 C6:2@95 | B5:1.5@85 A5:0.5@75 G5:2@80"  # pitch:beats@velocity
    bass: "C2:4@75 | G2:4@75"
form: [A]
```

### Export for a game

```powershell
.venv\Scripts\python scripts/export_game.py examples/ashen_king.yaml
```

This writes a folder with WAV files that contain loop points, one file per layer, bar positions and credits. For OGG files too, set the
environment variable `LNAE_FFMPEG` to the path of ffmpeg. When you release a game, include the credits in `CREDITS.txt`.

### Research instruments

21 more instruments, such as piano, guitar, organ and synthesizers, were trained on NSynth. The rights to its source sounds are unclear, so
**their weights are not distributed.** If you need them, train them yourself as described in [research/weights/README.md](research/weights/README.md) and put
`purpose: research` in the score. Do not sell those songs. Everything else still works if you delete the `research/` folder.

### Play MIDI

```powershell
.venv\Scripts\python scripts/play_midi.py examples/ode_to_joy.mid
```

The default instrument is the accordion. Choose another with, for example, `--instrument weights/horn44.pt`. You are told if notes fall outside its range.

### Train a new instrument

The datasets are not in this repository. Download them from the sources in [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) and unpack them into `data/`. Then, for example:

```powershell
.venv\Scripts\python scripts/train_wideband.py cello44
```

```powershell
.venv\Scripts\python scripts/publish_weights.py cello44
```

The first command trains in `runs/` (by default with up to 60% of the GPU's time and 1.2 GB of VRAM). The second copies only the weights needed for playing
to `weights/`, or to `research/weights/` if the data does not allow commercial use. Then register the instrument in [instruments.yaml](instruments.yaml).

## How it works

![From score through FourierKAN, levels, performance, DSP engine and mixer to WAV](docs/figures/overview-pipeline.svg)

The network does not produce a waveform. It sets the levels of 128 harmonics and 65 noise bands 252 times a second, and a DSP engine makes the sound.
Choirs use no network: their levels are computed from the throat shapes of singers (MRI). Percussion is synthesised from rules or from values measured in recordings.

### Inside one instrument: FourierKAN

![A FourierKAN with 4 inputs, three layers of 135 nodes and 194 outputs, and the learned curve of one connection](docs/figures/fourier-kan.svg)

All 16 instruments that use a network are FourierKANs. An ordinary network learns one number per connection; a FourierKAN learns **a curve, a sum of sine and cosine waves**, for each one.
The curves and bars in the figure come straight from the cello's weights. Whether this beats other networks is answered [below](#the-research-question-and-the-answer-so-far).

The structure is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How light is it?

Parts are made one at a time, added to the sum and discarded. Notes are synthesised in short pieces too (0.25 s on the CPU, 4 s on the GPU), so length and the number of players hardly raise the memory use.

| Song | Device | Peak RAM | Peak VRAM (tensors) |
|---|---|---|---|
| 78 s, 1,425 notes | CPU | 680 MB | – |
| 72 s, with a choir of 12 | CPU | 750 MB | – |
| 78 s, 1,425 notes | GPU | 1,174 MB | 152 MB |
| 72 s, with a choir of 12 | GPU | 1,263 MB | 432 MB |

- About 490 MB of this RAM is used just by loading PyTorch (the CUDA build). Using the GPU adds the CUDA libraries.
- The GPU value of the song with the choir was measured on 2026-12-28 with the previous choir, which used weights.
- The VRAM values count tensors only. PyTorch reserved 562 MB for the song with the choir, and the driver needs some more.
- Measure it yourself: `.venv\Scripts\python scripts/measure_memory.py examples/ashen_king.yaml --device cpu`

## The research question and the answer so far

> Does FourierKAN represent instrument timbre more efficiently than an MLP or SIREN of the same size?

- **Overall, not so far.** In the experiment with a synthetic instrument (E4), a plain MLP was best.
- **It was better at reproducing the notes it learned.** On a recorded reed (E5), the harmonic error was 1.1 dB for FourierKAN, 2.0 dB for SIREN and 3.9 dB for the MLP.
- On notes they had not learned, the harmonics of all three were wrong by 4 to 5 dB.

The reed is the only real instrument compared so far. All conditions and results, including the unfavourable ones, are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Repository layout

| Location | Contents |
|---|---|
| `src/lnae` | The engine: `dsp`, `models`, `performance`, `composition`, `datasets`, `training` |
| `weights/` | Trained instruments (for playing only) |
| `demos/` | Demo songs made with LNAE |
| `research/` | Settings and examples of the research instruments (no weights) |
| `instruments.yaml` | Level, reverb and playing habits of each instrument |
| `scripts/`, `configs/`, `examples/` | Programs, training settings, example scores |
| `docs/` | Structure, experiments, data sources, [what is left on the way to game music](docs/GAME_MUSIC.md) |
| `data/`, `runs/` | Recordings and results. Never uploaded to Git. |

For development, install with `uv sync`. Run `uv run python scripts/check_environment.py` to check the GPU that training needs, and `uv run pytest -q` for the tests.

## License

- **Code:** [MIT](LICENSE). Use, change and distribute it freely, commercially too.
- **Weights:** unlike the code, they follow the terms of the recordings they learned from. `weights/` was trained on TinySOL (CC BY 4.0) and VSCO 2 CE (CC0), so
  you can use it commercially if you give credit. The choirs use neither weights nor recordings; they are computed from the shape of the throat (MRI, CC0).
  The credits to include are in [weights/README.md](weights/README.md).
- **`research/`:** settings of the 21 instruments trained on NSynth. Use them for research only, even if you train them yourself.
- No recorded datasets are in this repository.
