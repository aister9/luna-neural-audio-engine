# LNAEのインストールとMCP接続（エージェント向け）

[한국어](install-mcp.md) | [English](install-mcp.en.md) | **日本語** | [简体中文](install-mcp.zh.md)

ユーザーにインストールを頼まれたエージェントが従う手順です。人が自分で行うこともできます。**ユーザーが使っているアプリ1つだけ**を接続し、
この文書を読んだというだけの理由で設定を変えないでください。

## 1. 準備

- Windows、約5 GBの空きディスク、[Git](https://git-scm.com/)、[uv](https://docs.astral.sh/uv/getting-started/installation/)が必要です。Pythonはuvがインストールします。
- 今後も消さないフォルダーにクローンします。一時フォルダーに置くと、あとで接続が切れます。すでにクローンしたフォルダーがあれば、それを使います。
- PyTorchまでインストールするとディスクを約4 GB使い、ダウンロードにも時間がかかるので、始める前にユーザーに伝えてください。

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

```powershell
uv sync --no-dev --no-editable
```

`--no-editable`を省かないでください。省くと、フォルダーのパスに韓国語などの文字があるときにPythonが起動しないことがあります。同じ理由で、以降のコマンドは`uv run`ではなく
`.venv\Scripts\python`を使います。

## 2. 検査

```powershell
.venv\Scripts\python scripts/setup_mcp.py check
```

`MCP OK:`と5つのツール名が表示されれば、サーバーは動いています。設定は変わりません。`scripts/check_environment.py`は学習用の検査なので、
NVIDIA GPUがないと失敗と表示されますが、演奏はCPUでもできます。

## 3. アプリに接続

| アプリ | 方法 |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop | `設定 > 開発者 > 構成を編集`で開くファイルに下のJSONを入れ、アプリを完全に終了してから開き直します。 |
| ChatGPTデスクトップアプリ | `設定 > MCPサーバー > サーバーを追加 > STDIO`に、下のJSONの`command`と`args`を入れます。 |
| Antigravity | 下のJSONを`~/.gemini/config/mcp_config.json`に入れます。 |

```powershell
.venv\Scripts\python scripts/setup_mcp.py json
```

このコマンドは、このパソコンのパスが入ったJSONを出力します。**既存のファイルを上書きせず**、`mcpServers`の中に`lnae`の項目だけを追加してください。
`codex`と`claude`のモードは、別の`lnae`の項目がすでにあれば、変更せずに止まります。その場合はユーザーに確認してください。

**待ち時間。** 1曲に数分かかることがありますが、Codexは標準ではツールを60秒しか待ちません。`codex`モードはこれを30分に延ばします。
自分で登録した場合は、`~/.codex/config.toml`の`[mcp_servers.lnae]`の下に次の2行を入れてください。

```toml
startup_timeout_sec = 60
tool_timeout_sec = 1800
```

ほかのアプリでも演奏中にタイムアウトになる場合は、ツールの制限時間を延ばすか、まず短い曲を頼んでください。

ウェブブラウザーのChatGPT、Claude、Geminiは、自分のパソコンのサーバーを起動できません。

## 4. 確認

1. アプリで新しい会話を開き、ツールの一覧に`lnae`があるか見ます。
2. `score_guide`を呼び出し、楽器の一覧が出るか見ます。
3. 「lnaeで8小節の短い曲を作って」と頼みます。WAVはリポジトリの`runs/songs/`にできます。

今の会話で新しいツールを読み込めない場合は、検査と登録は終わり、新しい会話での確認が残っているとユーザーに伝えてください。

## 問題が起きたら

- **`UnicodeDecodeError`と表示されてPythonが起動しない：** `--no-editable`なしでインストールされています。リポジトリの中の`.venv`フォルダーを消し、手順1のインストールコマンドをもう一度実行します。
- **`uv`コマンドが見つからない：** uvをインストールしてから、ターミナルを新しく開きます。

## 更新と削除

- 更新：同じフォルダーで`git pull`、`uv sync --no-dev --no-editable`、手順2の検査を順に実行します。
- フォルダーを移動した場合は、`lnae`の項目を消して接続し直します。パスが絶対パスだからです。
- 削除：`codex mcp remove lnae`または`claude mcp remove --scope user lnae`を実行し（ほかのアプリでは`lnae`の項目を削除）、フォルダーを消します。
