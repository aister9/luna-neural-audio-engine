"""Check the LNAE MCP server and connect it to an LLM app. `codex` and `claude` add LNAE to that app's own
settings; `check` and `json` change nothing."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADD = {"codex": ["mcp", "add", "lnae", "--"],
       "claude": ["mcp", "add", "--transport", "stdio", "--scope", "user", "lnae", "--"]}


def server_command() -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / "mcp_server.py")]


def probe(command: list[str]) -> str:
    """Start the server as an app would, and let it check an example score."""
    score = (ROOT / "examples" / "string_drive.yaml").read_text(encoding="utf-8")
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                                                     "clientInfo": {"name": "lnae-setup", "version": "1"}}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "check_score", "arguments": {"score": score}}},
    ]
    done = subprocess.run(command, input="".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages),
                          capture_output=True, encoding="utf-8", timeout=180)
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    if [reply.get("id") for reply in replies] != [1, 2, 3] or any("error" in reply for reply in replies):
        raise RuntimeError(f"the server did not answer as expected\n{done.stderr[-1500:]}")
    checked = replies[2]["result"]
    if checked["isError"]:
        raise RuntimeError(checked["content"][0]["text"])
    return ", ".join(tool["name"] for tool in replies[1]["result"]["tools"])


def allow_long_songs(config: Path) -> None:
    """Codex gives up after 10 s of starting and 60 s of playing, and a song takes minutes. Changes only our entry."""
    text = config.read_bytes().decode("utf-8")
    header, limits = "[mcp_servers.lnae]", {"startup_timeout_sec": 60, "tool_timeout_sec": 1800}
    wanted = tomllib.loads(text)
    wanted["mcp_servers"]["lnae"].update(limits)
    new = text.replace(header, header + "".join(f"\n{key} = {value}" for key, value in limits.items()), 1)
    if tomllib.loads(new) != wanted:
        raise RuntimeError(f"lnae was added, but add these lines under {header} in {config} yourself: {limits}")
    config.write_bytes(new.encode("utf-8"))


def register(app: str, command: list[str]) -> str:
    """Add the server with the app's own command line. An existing `lnae` entry is never replaced."""
    program = shutil.which(app)
    if not program:
        raise RuntimeError(f"the `{app}` command was not found. Use `json` and docs/install-mcp.md instead")
    home = Path.home()  # outside this repository, whose own .mcp.json would be mistaken for a user setting
    found = subprocess.run([program, "mcp", "get", "lnae"], capture_output=True, encoding="utf-8", errors="replace",
                           timeout=60, cwd=home)
    if found.returncode == 0:
        if command[1] in found.stdout:
            return f"{app} already has this server."
        raise RuntimeError(f"{app} already has another `lnae` server; it was left alone. See `{app} mcp get lnae`")
    subprocess.run([program, *ADD[app], *command], check=True, timeout=60, cwd=home)
    if app == "codex":
        allow_long_songs(Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml")
    return f"Added lnae to {app}."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=["check", "json", "codex", "claude"])
    mode = parser.parse_args().mode
    sys.stdout.reconfigure(encoding="utf-8")  # paths may hold any character
    command = server_command()
    try:
        print("MCP OK:", probe(command), file=sys.stderr)
        if mode == "json":
            print(json.dumps({"mcpServers": {"lnae": {"command": command[0], "args": command[1:]}}},
                             indent=2, ensure_ascii=False))
        elif mode != "check":
            print(register(mode, command), "Open a new session there and ask for a song.")
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
