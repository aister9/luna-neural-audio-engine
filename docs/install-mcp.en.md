# Installing LNAE and connecting MCP: a guide for agents

[한국어](install-mcp.md) | **English** | [日本語](install-mcp.ja.md) | [简体中文](install-mcp.zh.md)

Agents follow these steps when a user asks them to install LNAE. You can also follow them by hand. **Connect only the app the user is using**, and
do not change any settings just because you have read this document.

## 1. Preparation

- You need Windows, about 5 GB of free disk space, [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python.
- Clone into a folder that will stay. If you use a temporary folder, the connection breaks later. If the user already has a clone, use it.
- With PyTorch the installation takes about 4 GB on disk, and the download takes a while. Tell the user before you start.

```powershell
git clone https://github.com/aister9/luna-neural-audio-engine.git
```

```powershell
cd luna-neural-audio-engine
```

```powershell
uv sync --no-dev --no-editable
```

Do not leave out `--no-editable`. Without it, Python may fail to start when the folder's path contains letters such as Korean ones. For the same reason, the commands below use
`.venv\Scripts\python` instead of `uv run`.

## 2. Check

```powershell
.venv\Scripts\python scripts/setup_mcp.py check
```

The server works if you see `MCP OK:` and the names of 5 tools. This changes no settings. `scripts/check_environment.py` is a check for training and
fails without an NVIDIA GPU, but LNAE can play on the CPU too.

## 3. Connect an app

| App | How |
|---|---|
| Codex CLI | `.venv\Scripts\python scripts/setup_mcp.py codex` |
| Claude Code (CLI) | `.venv\Scripts\python scripts/setup_mcp.py claude` |
| Claude Desktop | Put the JSON below into the file opened by `Settings > Developer > Edit Config`, then quit the app completely and reopen it. |
| ChatGPT desktop app | Enter the `command` and `args` of the JSON below in `Settings > MCP servers > Add server > STDIO`. |
| Antigravity | Put the JSON below into `~/.gemini/config/mcp_config.json`. |

```powershell
.venv\Scripts\python scripts/setup_mcp.py json
```

This prints the JSON with the paths of this computer filled in. **Do not overwrite the existing file**; add only the `lnae` entry inside `mcpServers`.
The `codex` and `claude` modes stop without changing anything if there is already a different `lnae` entry. Ask the user in that case.

**Time limits.** One song can take several minutes, but by default Codex waits only 60 seconds for a tool. The `codex` mode raises this to 30 minutes.
If you registered the server yourself, add these two lines under `[mcp_servers.lnae]` in `~/.codex/config.toml`.

```toml
startup_timeout_sec = 60
tool_timeout_sec = 1800
```

If another app times out while playing, raise its limit for tools, or ask for a short song first.

ChatGPT, Claude and Gemini in a web browser cannot start a server on your computer.

## 4. Confirm

1. Open a new conversation in the app and see whether `lnae` is in the list of tools.
2. Call `score_guide` and see whether the list of instruments appears.
3. Ask: "Use lnae to make a short song of 8 bars." The WAV file appears in `runs/songs/` in the repository.

If the new tools cannot be loaded in the current conversation, tell the user that the check and the registration are done and that this step remains for a new conversation.

## Troubleshooting

- **Python does not start and shows `UnicodeDecodeError`:** LNAE was installed without `--no-editable`. Delete the `.venv` folder in the repository and run the installation command of step 1 again.
- **The `uv` command is not found:** install uv, then open a new terminal.

## Updating and removing

- Update: in the same folder, run `git pull`, then `uv sync --no-dev --no-editable`, then the check of step 2.
- If you moved the folder, delete the `lnae` entry and connect again, because the paths are absolute.
- Remove: run `codex mcp remove lnae` or `claude mcp remove --scope user lnae` (in other apps, delete the `lnae` entry), then delete the folder.
