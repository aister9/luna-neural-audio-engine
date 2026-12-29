# Luna Neural Audio Engine (LNAE)

[한국어](README.md) | [English](README.en.md) | **日本語** | [简体中文](README.zh.md)

楽譜を受け取り、**このプロジェクトで学習したニューラル楽器**で演奏するローカル音楽エンジンです。最終目標は、LLMに場面を説明すると、
ゲームにそのまま使えるインスト曲が自分のパソコンで出来上がることです。

- **軽量です。** 楽器1つは約2 MBで、70秒台の曲をCPUだけで、最大RAM約750 MBで作れます。
  録音は再生せず、毎回新しく合成します。[測定値](#どのくらい軽いか)
- **33種類の楽器**とドラム、ティンパニ：ピアノ、ギター、ベース、ハープ、マレット、弦楽器、木管、金管、アコーディオン、母音で歌う合唱。全部で32 MBで、学習に使った録音は
  商用利用が認められています。
- **シンセサイザー14種類**、ラジオ・レコード・火花・感電・グリッチの**ノイズ5種類**とダンス用ドラム、ミキシング用エフェクト（EQ、コンプレッサー、ドライブ、ディレイ、サイドチェイン、オートメーション）もあります。
  シンセは録音もニューラルネットも使わずに計算するので、出典の表記は不要です。
- **無料です。** コードはMITライセンスで、楽器は出典を表記すれば使えます。[詳しく](#ライセンス)
- **ゲーム向けの出力。** 継ぎ目のないループ、レイヤー別ファイル、小節の位置（`cues.json`）、出典表記（`CREDITS.txt`）。
- **LLMが作曲。** 契約中のLLMアプリを[MCPで接続](#エージェントでインストールしてmcpに接続する)します。有料APIは必要ありません。

まだ研究段階です。独奏の弦楽器と合唱はシンセサイザーのように聞こえることがあり、歌詞のあるボーカルはありません。

**個人が自費で行っている研究です。** 学校、会社、研究助成とは関係ありません。

## 聴いてみる

再生ボタンを押すと、このページでそのまま聴けます。動画は1枚の画像に曲を付けたものです。楽器の音はすべてLNAEが合成したもので、録音を再生している箇所はありません。楽譜もリポジトリにあります。

音が出ないときはプレーヤーのミュートを解除し、再生できないときはページを再読み込みしてください。プレーヤーが表示されない場合は、各曲の元のMP4をダウンロードして聴けます。

**Velvet Gloves at Midnight** · 真夜中の博物館、ジャズ・ノワール · [楽譜](examples/velvet_gloves.yaml) · [元のMP4](demos/velvet_gloves.mp4)

https://github.com/user-attachments/assets/97c2d9a4-edc4-4422-82c2-38b182115027

**Blackwater Gambit** · 嵐の中の海賊船の追跡 · [楽譜](examples/blackwater_gambit.yaml) · [元のMP4](demos/blackwater_gambit.mp4)

https://github.com/user-attachments/assets/1b850f1e-892b-4935-b7f9-83941ff0fefa

**Honeybell Quay** · 鐘が鳴る港町 · [楽譜](examples/honeybell_quay.yaml) · [元のMP4](demos/honeybell_quay.mp4)

https://github.com/user-attachments/assets/7df5a899-46db-4343-95ba-276e1988a9da

作曲：最初の2曲はGemini、最後の曲はClaude。画像：Codex。楽器が学習した録音：TinySOL（CC BY 4.0）、VSCO 2 CE（CC0）。合唱は録音を使わず、声楽家のMRI（CC0）から計算しました。

## エージェントでインストールしてMCPに接続する

CodexやClaude Codeのように、自分のパソコンでコマンドを実行できるエージェントに次の文を送ってください。

> https://github.com/aister9/luna-neural-audio-engine をインストールして、今使っているエージェントにMCPを接続して。リポジトリのdocs/install-mcp.ja.mdに従い、既存の設定は残したまま、`score_guide`の呼び出しまで確認して。

接続できたら、新しい会話で曲を頼みます。楽譜を書き、検査し、演奏するのはエージェントです。

> lnaeで、雨の夜の町の曲を1分くらいで作って。アコーディオンがテーマを演奏して、ゲームでループできるようにして。

曲はリポジトリの`runs/songs/`にWAVで保存されます。LLMは音を聴けないので、自分で聴いて「合唱をもっと大きく」「中盤をもっと静かに」のように
直したい点を伝えてください。

### 自分でインストールする

Windows、[Git](https://git-scm.com/)、[uv](https://docs.astral.sh/uv/getting-started/installation/)と、約5 GBの空きディスクが必要です。Pythonはuvがインストールします。
GPUがなくても演奏できますが、遅くなります。学習済みの楽器はリポジトリに入っているので、別にダウンロードするものはありません。

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

PyTorchまでインストールすると、ディスクを約4 GB使います。

```powershell
uv sync --no-dev --no-editable
```

使うアプリに合うコマンドを1つ実行します。サーバーが動くか検査してから接続し、既存の設定は上書きしません。

| アプリ | コマンド |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop、ChatGPTデスクトップ、Antigravity | `.venv\Scripts\python scripts/setup_mcp.py json`の出力を[アプリの設定に追加](docs/install-mcp.ja.md#3-アプリに接続) |
| 接続せずに検査だけ | `.venv\Scripts\python scripts/setup_mcp.py check` |

アプリを開き直すと、`lnae`のツールが5つ表示されます。

| ツール | 役割 |
|---|---|
| `score_guide` | 楽譜の形式と楽器の一覧 |
| `style_guide` | ボス戦、町、ダンジョンなど、ゲーム音楽の書き方 |
| `check_score` | 演奏する前に楽譜の誤りを検査 |
| `render_song` | 曲を演奏してWAVで保存 |
| `export_for_game` | ループとレイヤー別ファイルで書き出し |

## 使い方

### 楽譜から曲を作る

```powershell
.venv\Scripts\python scripts/render_song.py examples/string_drive.yaml
```

`runs/songs/`にWAVができます。上書きはせず、番号が増えます。ほかの楽譜は[examples/](examples)にあります。
楽譜は次のようなYAMLファイルです。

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
    melody: "E5:1@80 G5:1@85 C6:2@95 | B5:1.5@85 A5:0.5@75 G5:2@80"  # 音:拍@強さ
    bass: "C2:4@75 | G2:4@75"
form: [A]
```

### ゲーム用に書き出す

```powershell
.venv\Scripts\python scripts/export_game.py examples/ashen_king.yaml
```

ループ位置の入ったWAV、レイヤー別ファイル、小節の位置、出典表記を1つのフォルダーに書き出します。OGGも必要なら、環境変数`LNAE_FFMPEG`に
ffmpegのパスを入れてください。ゲームを配布するときは、`CREDITS.txt`の出典も表記してください。

### 研究用の楽器

ピアノ、ギター、オルガン、シンセサイザーなど21種類は、NSynthで学習しました。元の音源の権利がはっきりしないため、**重みは配布していません。**
必要な場合は[research/weights/README.md](research/weights/README.md)に従って自分で学習し、楽譜に`purpose: research`と書いてください。
その曲は販売しないでください。`research/`フォルダーを消しても、ほかはそのまま動きます。

### MIDIを演奏する

```powershell
.venv\Scripts\python scripts/play_midi.py examples/ode_to_joy.mid
```

標準の楽器はアコーディオンです。`--instrument weights/horn44.pt`のように変えられ、音域を外れる音があれば知らせます。

### 新しい楽器を学習する

データはリポジトリにありません。[docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)の出典から自分でダウンロードして`data/`に展開し、たとえば次のように実行します。

```powershell
.venv\Scripts\python scripts/train_wideband.py cello44
```

```powershell
.venv\Scripts\python scripts/publish_weights.py cello44
```

最初のコマンドは`runs/`で学習します（標準ではGPU時間の60%、VRAM 1.2 GBまで）。2つ目のコマンドは、演奏に必要な重みだけを
`weights/`にコピーします。商用利用が認められていないデータで学習した場合は、`research/weights/`に入ります。そのあと[instruments.yaml](instruments.yaml)に登録します。

## 仕組み

![楽譜からFourierKAN、大きさ、演奏、DSPエンジン、ミキサーを経てWAVになる流れ](docs/figures/overview-pipeline.svg)

ニューラルネットは波形を作りません。128個の倍音と65個のノイズ帯域の大きさを1秒に252回決め、音はDSPエンジンが作ります。
合唱はニューラルネットを使わず、声楽家の声道の形（MRI）から大きさを計算します。打楽器は、規則や、録音から測った値で合成します。

### 1つの楽器の中身：FourierKAN

![入力4個、135ノードの層が3つ、出力194個のFourierKANと、1本の接続が学習した曲線](docs/figures/fourier-kan.svg)

ニューラルネットを使う16種類の楽器は、すべてFourierKANです。普通のニューラルネットは接続ごとに数値を1つ学習しますが、FourierKANは接続ごとに、**サイン波とコサイン波を足した曲線**を学習します。
図の曲線と棒は、チェロの重みからそのまま取り出したものです。ほかのニューラルネットより優れているかどうかは、[下](#研究の問いとこれまでの答え)に書きました。

詳しい構造は[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)にあります。

## どのくらい軽いか

パートを1つずつ作り、合計に足したら捨てます。音も短く区切って（CPUは0.25秒、GPUは4秒）合成するので、曲の長さや奏者の数が増えても、メモリはほとんど増えません。

| 曲 | デバイス | 最大RAM | 最大VRAM（テンソル） |
|---|---|---|---|
| 78秒、1,425音 | CPU | 680 MB | – |
| 72秒、12人の合唱を含む | CPU | 750 MB | – |
| 78秒、1,425音 | GPU | 1,174 MB | 152 MB |
| 72秒、12人の合唱を含む | GPU | 1,263 MB | 432 MB |

- このRAMのうち約490 MBは、PyTorch（CUDA版）を読み込むだけで使う量です。GPUを使うと、CUDAライブラリの分が加わります。
- 合唱を含む曲のGPUの値は2026-12-28に、重みを使っていた以前の合唱で測ったものです。
- VRAMの値はテンソルだけを数えたものです。PyTorchが確保した量は合唱の曲で562 MBで、ドライバーの分がさらに加わります。
- 自分で測る：`.venv\Scripts\python scripts/measure_memory.py examples/ashen_king.yaml --device cpu`

## 研究の問いと、これまでの答え

> FourierKANは、同じ大きさのMLPやSIRENより、楽器の音色を効率よく表現できるか？

- **全体としては、まだそうとは言えません。** 合成した楽器の実験（E4）では、普通のMLPが最も良い結果でした。
- **学習した音の再現では有利でした。** 録音したリード楽器（E5）の倍音誤差は、FourierKANが1.1 dB、SIRENが2.0 dB、MLPが3.9 dBでした。
- 学習していない音では、3つのモデルとも倍音が4～5 dBずれました。

実際の楽器で比べたのは、このリード楽器だけです。条件と、不利な結果も含むすべての結果は[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)にあります。

## リポジトリの構成

| 場所 | 内容 |
|---|---|
| `src/lnae` | エンジン：`dsp`、`models`、`performance`、`composition`、`datasets`、`training` |
| `weights/` | 学習済みの楽器（演奏専用） |
| `demos/` | LNAEで作ったデモ曲 |
| `research/` | 研究用の楽器の設定と例（重みなし） |
| `instruments.yaml` | 楽器ごとの音量、残響、演奏のくせ |
| `scripts/`、`configs/`、`examples/` | 実行ファイル、学習設定、楽譜の例 |
| `docs/` | 構造、実験、データの出典、[ゲーム音楽までに残っている作業](docs/GAME_MUSIC.md) |
| `data/`、`runs/` | 録音と結果。Gitには上げません。 |

開発環境は`uv sync`でインストールします。学習に必要なGPUまで検査するには`uv run python scripts/check_environment.py`、テストは`uv run pytest -q`です。

## ライセンス

- **コード：** [MIT](LICENSE)。商用でも自由に使い、変更し、配布できます。
- **重み：** コードと違い、学習した録音の条件に従います。`weights/`はTinySOL（CC BY 4.0）とVSCO 2 CE（CC0）で学習したので、
  出典を表記すれば商用でも使えます。合唱は重みも録音も使わず、声道の形（MRI、CC0）から計算します。
  表記する内容は[weights/README.md](weights/README.md)にあります。
- **`research/`：** NSynthで学習する21種類の設定です。自分で学習した場合も、研究用にだけ使ってください。
- 録音のデータセットは、このリポジトリにはありません。
