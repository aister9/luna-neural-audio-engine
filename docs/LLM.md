# Composing with an LLM

`scripts/mcp_server.py` is a local MCP server. An LLM app you already subscribe to starts it and gets
five tools: `score_guide`, `style_guide`, `check_score`, `render_song` and `export_for_game`. No API key is involved, and LNAE itself
sends nothing over the network. The app does send your prompts, the scores and the tool results
(including local file paths) to its provider.

Scores and WAV files go to `runs/songs/`, one numbered version per render. `export_for_game` (or
`scripts/export_game.py`) writes a folder with a seamless loop, one file per layer, bar times and credits. For Ogg
files set the environment variable `LNAE_FFMPEG` to the path of ffmpeg.

## Connect an app

Replace `ROOT` with the full path of this repository.

| | |
|---|---|
| Command | `ROOT\.venv\Scripts\python.exe` |
| Argument | `ROOT\scripts\mcp_server.py` |

**Claude Desktop.** Settings > Developer > Edit Config, then quit and reopen the app. Double every
backslash in the paths:

```json
{"mcpServers": {"lnae": {"command": "ROOT\\.venv\\Scripts\\python.exe", "args": ["ROOT\\scripts\\mcp_server.py"]}}}
```

**Claude Code, and the Code tab of the Claude app.** The same JSON in `.mcp.json` at the root of this
repository. Start a new session there and approve the server when asked. Git ignores the file because
its paths belong to one computer.

**ChatGPT desktop app or Codex.** Settings > MCP servers > Add server > STDIO. ChatGPT in a web
browser cannot start a local server.

**Gemini.** Google's Antigravity supports local servers through `~/.gemini/config/mcp_config.json`. The Gemini
website cannot start one.

Only the server has been tested, with both protocol generations. None of these apps has been
connected yet.

## Ask for a song

> Use lnae to write a melancholic waltz of about one minute with a clear climax.

For apps without MCP, paste the output of `score_guide` and render the answer from Python:
`Studio(Path(".")).render(text)`. `examples/lantern_waltz.yaml` is a complete score.
