# LNAE for agents

- Asked to install LNAE or connect its MCP server: follow [docs/install-mcp.en.md](docs/install-mcp.en.md) (also in Korean, Japanese and Chinese). Set up only the app the
  user uses, keep existing settings, and check a real tool call.
- Asked for music: use the `lnae` MCP tools in this order: `score_guide`, (`style_guide` for games), `check_score`,
  `render_song`. Without MCP, write a YAML score like those in `examples/` and run `.venv\Scripts\python scripts/render_song.py SCORE`.
- Asked to change the code: read [CLAUDE.md](CLAUDE.md) first.
