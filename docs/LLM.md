# Composing with an LLM

`scripts/mcp_server.py` is a local MCP server. An LLM app you already subscribe to starts it and gets
five tools: `score_guide`, `style_guide`, `check_score`, `render_song` and `export_for_game`. No API key is involved, and LNAE itself
sends nothing over the network. The app does send your prompts, the scores and the tool results
(including local file paths) to its provider.

Scores and WAV files go to `runs/songs/`, one numbered version per render. `export_for_game` (or
`scripts/export_game.py`) writes a folder with a seamless loop, one file per layer, bar times and credits. For Ogg
files set the environment variable `LNAE_FFMPEG` to the path of ffmpeg.

## Connect an app

Follow [install-mcp.md](install-mcp.md) (Korean, written for people and agents). In short, `scripts/setup_mcp.py codex`
or `claude` adds the server to that app, and `json` prints the entry for any other app. Each mode first starts the
server and lets it check a score.

Registration was tested with the real Codex and Claude Code command lines and temporary settings. Claude Desktop, the
ChatGPT app and Antigravity follow their documentation and were not tested.

## Ask for a song

> Use lnae to write a melancholic waltz of about one minute with a clear climax.

For apps without MCP, paste the output of `score_guide` and render the answer with
`scripts/render_song.py`. `examples/string_drive.yaml` is a complete score.
