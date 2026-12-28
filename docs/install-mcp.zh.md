# 安装 LNAE 并连接 MCP（面向智能体）

[한국어](install-mcp.md) | [English](install-mcp.en.md) | [日本語](install-mcp.ja.md) | **简体中文**

这是用户请智能体安装 LNAE 时应遵循的步骤，也可以由人手动完成。**只连接用户正在使用的那一个应用**，
不要仅仅因为读了本文档就更改设置。

## 1. 准备

- 需要 Windows、约 5 GB 可用磁盘空间、[Git](https://git-scm.com/) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。Python 由 uv 安装。
- 请克隆到以后不会删除的文件夹。如果放在临时文件夹中，连接以后会失效。如果已有克隆好的文件夹，就使用它。
- 连同 PyTorch 一起安装约占用 4 GB 磁盘空间，下载也需要一些时间，开始前请告知用户。

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

```powershell
uv sync --no-dev --no-editable
```

不要省略 `--no-editable`。否则当文件夹路径含有韩文等字符时，Python 可能无法启动。出于同样的原因，后面的命令使用
`.venv\Scripts\python`，而不是 `uv run`。

## 2. 检查

```powershell
.venv\Scripts\python scripts/setup_mcp.py check
```

如果显示 `MCP OK:` 和 5 个工具的名称，说明服务器工作正常。此命令不会更改设置。`scripts/check_environment.py` 是训练用的检查，
没有 NVIDIA GPU 时会显示失败，但演奏用 CPU 也可以。

## 3. 连接应用

| 应用 | 方法 |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop | 把下面的 JSON 放入通过 `设置 > 开发者 > 编辑配置` 打开的文件，然后完全退出并重新打开应用。 |
| ChatGPT 桌面应用 | 在 `设置 > MCP 服务器 > 添加服务器 > STDIO` 中填入下面 JSON 的 `command` 和 `args`。 |
| Antigravity | 把下面的 JSON 放入 `~/.gemini/config/mcp_config.json`。 |

```powershell
.venv\Scripts\python scripts/setup_mcp.py json
```

此命令会输出已填好本机路径的 JSON。**不要覆盖已有文件**，只在 `mcpServers` 中添加 `lnae` 这一项。
如果已经存在另一个 `lnae` 项，`codex` 和 `claude` 模式会停止，不做任何更改。这时请询问用户。

**等待时间。** 一首曲子可能需要几分钟，而 Codex 默认只等待工具 60 秒。`codex` 模式会把它延长到 30 分钟。
如果是手动注册的，请在 `~/.codex/config.toml` 的 `[mcp_servers.lnae]` 下面加入这两行：

```toml
startup_timeout_sec = 60
tool_timeout_sec = 1800
```

如果其他应用在演奏过程中也超时，请延长工具的时间限制，或者先请它写一首短曲。

网页浏览器中的 ChatGPT、Claude 和 Gemini 无法启动你电脑上的服务器。

## 4. 确认

1. 在应用中打开新对话，查看工具列表中是否有 `lnae`。
2. 调用 `score_guide`，查看是否出现乐器列表。
3. 提出请求：“用 lnae 写一首 8 小节的短曲。”WAV 会出现在仓库的 `runs/songs/` 中。

如果当前对话无法加载新工具，请告诉用户：检查和注册已经完成，还需要在新对话中确认。

## 遇到问题时

- **Python 无法启动并显示 `UnicodeDecodeError`：** 安装时没有使用 `--no-editable`。请删除仓库中的 `.venv` 文件夹，然后重新运行第 1 步的安装命令。
- **找不到 `uv` 命令：** 安装 uv 后，重新打开终端。

## 更新与卸载

- 更新：在同一文件夹中依次运行 `git pull`、`uv sync --no-dev --no-editable` 和第 2 步的检查。
- 如果移动了文件夹，请删除 `lnae` 项并重新连接，因为使用的是绝对路径。
- 卸载：运行 `codex mcp remove lnae` 或 `claude mcp remove --scope user lnae`（其他应用则删除 `lnae` 项），然后删除文件夹。
