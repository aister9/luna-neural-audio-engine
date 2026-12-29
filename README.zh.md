# Luna Neural Audio Engine (LNAE)

[한국어](README.md) | [English](README.en.md) | [日本語](README.ja.md) | **简体中文**

一个本地音乐引擎：读取乐谱，用**本项目自行训练的神经网络乐器**演奏。最终目标是，向 LLM 描述一个场景，
就能在自己的电脑上得到可以直接放进游戏的器乐。

- **轻量。** 每件乐器约 2 MB；只用 CPU 制作一首 70 多秒的曲子，内存峰值约 750 MB。
  不播放录音，每次都重新合成。[测量数据](#有多轻量)
- **33 种乐器**，外加鼓组和定音鼓：钢琴、吉他、贝斯、竖琴、槌击乐器、弦乐、木管、铜管、手风琴，以及用元音演唱的合唱。总共 32 MB，训练所用的录音
  允许商业使用。
- **14 种合成器**、**5 种噪声**（收音机、旧唱片、电火花、触电、故障音）、舞曲鼓组和混音效果（EQ、压缩、失真、延迟、侧链、自动化）。合成器完全由计算得出，不使用录音或神经网络，
  因此无需注明出处。
- **免费。** 代码采用 MIT 许可证，乐器只需注明出处。[详情](#许可证)
- **面向游戏的输出。** 无缝循环、分层文件、小节位置（`cues.json`）、出处说明（`CREDITS.txt`）。
- **由 LLM 作曲。** [通过 MCP 连接](#用智能体安装并连接-mcp)你已订阅的 LLM 应用，不需要付费 API。

项目仍处于研究阶段。独奏弦乐和合唱有时听起来像合成器，也没有带歌词的人声。

**这是个人自费进行的研究。** 与任何学校、公司或科研项目无关。

## 试听

按下播放按钮，即可直接在本页收听。每个视频都是一张图片配上曲子。所有乐器声音都由 LNAE 合成，没有播放任何录音。乐谱也在仓库中。

如果没有声音，请取消播放器的静音；如果无法播放，请刷新页面。如果看不到播放器，可以下载每首曲子旁的原始 MP4 收听。

**Velvet Gloves at Midnight** · 午夜博物馆，黑色爵士 · [乐谱](examples/velvet_gloves.yaml) · [原始 MP4](demos/velvet_gloves.mp4)

https://github.com/user-attachments/assets/97c2d9a4-edc4-4422-82c2-38b182115027

**Blackwater Gambit** · 暴风雨中的海盗船追逐 · [乐谱](examples/blackwater_gambit.yaml) · [原始 MP4](demos/blackwater_gambit.mp4)

https://github.com/user-attachments/assets/1b850f1e-892b-4935-b7f9-83941ff0fefa

**Honeybell Quay** · 钟声回荡的港口小镇 · [乐谱](examples/honeybell_quay.yaml) · [原始 MP4](demos/honeybell_quay.mp4)

https://github.com/user-attachments/assets/7df5a899-46db-4343-95ba-276e1988a9da

作曲：前两首 Gemini，最后一首 Claude。图片：Codex。乐器训练所用的录音：TinySOL（CC BY 4.0）、VSCO 2 CE（CC0）。合唱没有使用录音，而是根据歌唱者的 MRI（CC0）计算得出。

## 用智能体安装并连接 MCP

把下面这段话发给能在你电脑上执行命令的智能体，例如 Codex 或 Claude Code。

> 请安装 https://github.com/aister9/luna-neural-audio-engine ，并把它的 MCP 连接到我正在使用的智能体。按照仓库中的 docs/install-mcp.zh.md 操作，保留现有设置，并确认能够成功调用 `score_guide`。

连接后，在新对话中请它写曲子。写乐谱、检查和演奏都由智能体完成。

> 用 lnae 写一首约一分钟的雨夜小镇音乐。由手风琴演奏主题，并且可以在游戏中循环播放。

曲子以 WAV 格式保存在仓库的 `runs/songs/` 中。LLM 听不到声音，所以请你自己听，然后告诉它要改什么，
例如“合唱再响一点”“中段再安静一点”。

### 手动安装

需要 Windows、[Git](https://git-scm.com/)、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和约 5 GB 的可用磁盘空间。Python 由 uv 安装。
没有 GPU 也能演奏，只是较慢。训练好的乐器已包含在仓库中，无需另外下载。

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

连同 PyTorch 一起安装后，约占用 4 GB 磁盘空间。

```powershell
uv sync --no-dev --no-editable
```

运行与你的应用对应的一条命令。它会先检查服务器是否正常，再进行连接，不会覆盖已有设置。

| 应用 | 命令 |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop、ChatGPT 桌面版、Antigravity | 把 `.venv\Scripts\python scripts/setup_mcp.py json` 的输出[添加到应用设置](docs/install-mcp.zh.md#3-连接应用) |
| 只检查，不连接 | `.venv\Scripts\python scripts/setup_mcp.py check` |

重新打开应用后，会看到 5 个 `lnae` 工具。

| 工具 | 作用 |
|---|---|
| `score_guide` | 乐谱格式和乐器列表 |
| `style_guide` | 游戏音乐的写法：Boss 战、城镇、地下城等 |
| `check_score` | 演奏前检查乐谱中的错误 |
| `render_song` | 演奏曲子并保存为 WAV |
| `export_for_game` | 导出循环和分层文件 |

## 使用方法

### 用乐谱制作曲子

```powershell
.venv\Scripts\python scripts/render_song.py examples/string_drive.yaml
```

WAV 会保存到 `runs/songs/`。不会覆盖旧文件，而是递增编号。更多乐谱见 [examples/](examples)。
乐谱是这样的 YAML 文件：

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
    melody: "E5:1@80 G5:1@85 C6:2@95 | B5:1.5@85 A5:0.5@75 G5:2@80"  # 音高:拍数@力度
    bass: "C2:4@75 | G2:4@75"
form: [A]
```

### 导出给游戏使用

```powershell
.venv\Scripts\python scripts/export_game.py examples/ashen_king.yaml
```

它会把带循环点的 WAV、分层文件、小节位置和出处说明写入一个文件夹。如果还需要 OGG，请把环境变量 `LNAE_FFMPEG` 设为
ffmpeg 的路径。发布游戏时，请一并注明 `CREDITS.txt` 中的出处。

### 研究用乐器

钢琴、吉他、管风琴、合成器等 21 种乐器是用 NSynth 训练的。由于原始音源的权利不明确，**不分发这些权重。**
如有需要，请按照 [research/weights/README.md](research/weights/README.md) 自行训练，并在乐谱中写上 `purpose: research`。
请不要出售这样制作的曲子。删除 `research/` 文件夹不影响其他功能。

### 演奏 MIDI

```powershell
.venv\Scripts\python scripts/play_midi.py examples/ode_to_joy.mid
```

默认乐器是手风琴。可以用 `--instrument weights/horn44.pt` 这样的选项更换；如果有超出音域的音符，程序会提示。

### 训练新乐器

仓库中没有数据集。请从 [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) 列出的来源自行下载，解压到 `data/`，然后运行，例如：

```powershell
.venv\Scripts\python scripts/train_wideband.py cello44
```

```powershell
.venv\Scripts\python scripts/publish_weights.py cello44
```

第一条命令在 `runs/` 中训练（默认最多使用 60% 的 GPU 时间和 1.2 GB 显存）。第二条命令只把演奏所需的权重复制到
`weights/`；如果训练数据不允许商业使用，则复制到 `research/weights/`。之后在 [instruments.yaml](instruments.yaml) 中登记。

## 原理

![乐谱经过 FourierKAN、强度、演奏、DSP 引擎和混音器变成 WAV 的过程](docs/figures/overview-pipeline.svg)

神经网络并不生成波形。它每秒 252 次确定 128 个泛音和 65 个噪声频带的强度，声音则由 DSP 引擎生成。
合唱不使用神经网络，而是根据歌唱者的声道形状（MRI）计算强度。打击乐根据规则或从录音中测得的数值合成。

### 一件乐器的内部：FourierKAN

![有 4 个输入、三层各 135 个节点和 194 个输出的 FourierKAN，以及一条连接学到的曲线](docs/figures/fourier-kan.svg)

使用神经网络的 16 种乐器全部是 FourierKAN。普通神经网络的每条连接只学习一个数字，而 FourierKAN 的每条连接学习**一条由正弦波和余弦波相加而成的曲线**。
图中的曲线和柱形直接取自大提琴的权重。它是否优于其他神经网络，见[下文](#研究问题与目前的答案)。

详细结构见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 有多轻量

声部逐个生成，加入总和后即丢弃。音符也分成小段合成（CPU 每段 0.25 秒，GPU 每段 4 秒），因此曲子长度和演奏者人数几乎不会增加内存占用。

| 曲子 | 设备 | 内存峰值 | 显存峰值（张量） |
|---|---|---|---|
| 78 秒，1,425 个音符 | CPU | 680 MB | – |
| 72 秒，含 12 人合唱 | CPU | 750 MB | – |
| 78 秒，1,425 个音符 | GPU | 1,174 MB | 152 MB |
| 72 秒，含 12 人合唱 | GPU | 1,263 MB | 432 MB |

- 其中约 490 MB 内存仅加载 PyTorch（CUDA 版）就会占用。使用 GPU 时还要加上 CUDA 库。
- 含合唱曲子的 GPU 数值是 2026-12-28 用旧版合唱（使用权重）测得的。
- 显存数值只统计张量。合唱曲中 PyTorch 预留了 562 MB，驱动程序还会另外占用一些。
- 自行测量：`.venv\Scripts\python scripts/measure_memory.py examples/ashen_king.yaml --device cpu`

## 研究问题与目前的答案

> 与同等规模的 MLP 和 SIREN 相比，FourierKAN 能否更高效地表示乐器音色？

- **总体来说，目前还不能。** 在合成乐器的实验（E4）中，普通的 MLP 表现最好。
- **在重现学过的音符方面有优势。** 在录制的簧片乐器（E5）上，泛音误差为 FourierKAN 1.1 dB、SIREN 2.0 dB、MLP 3.9 dB。
- 对于没有学过的音符，三种模型的泛音都有 4～5 dB 的误差。

目前比较过的真实乐器只有这一件簧片乐器。实验条件和全部结果（包括不利的结果）见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 仓库结构

| 位置 | 内容 |
|---|---|
| `src/lnae` | 引擎：`dsp`、`models`、`performance`、`composition`、`datasets`、`training` |
| `weights/` | 训练好的乐器（仅供演奏） |
| `demos/` | 用 LNAE 制作的示例曲 |
| `research/` | 研究用乐器的设置和示例（不含权重） |
| `instruments.yaml` | 每件乐器的音量、混响和演奏习惯 |
| `scripts/`、`configs/`、`examples/` | 可运行的程序、训练设置、示例乐谱 |
| `docs/` | 结构、实验、数据来源、[距离游戏音乐还有哪些工作](docs/GAME_MUSIC.md) |
| `data/`、`runs/` | 录音和结果，不上传到 Git。 |

开发环境用 `uv sync` 安装。要检查训练所需的 GPU，运行 `uv run python scripts/check_environment.py`；运行测试用 `uv run pytest -q`。

## 许可证

- **代码：** [MIT](LICENSE)。可以自由使用、修改和分发，包括商业用途。
- **权重：** 与代码不同，权重遵循训练录音的条款。`weights/` 是用 TinySOL（CC BY 4.0）和 VSCO 2 CE（CC0）训练的，
  注明出处即可商用。合唱既不用权重也不用录音，而是根据声道形状（MRI，CC0）计算得出。
  需要注明的内容见 [weights/README.md](weights/README.md)。
- **`research/`：** 用 NSynth 训练的 21 种乐器的设置。即使自行训练，也请只用于研究。
- 仓库中不包含任何录音数据集。
