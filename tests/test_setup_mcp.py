import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_mcp.py"
spec = importlib.util.spec_from_file_location("setup_mcp", SCRIPT)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def test_json_mode_probes_the_server_and_prints_only_the_settings():
    done = subprocess.run([sys.executable, str(SCRIPT), "json"], capture_output=True, encoding="utf-8", timeout=200)
    entry = json.loads(done.stdout)["mcpServers"]["lnae"]
    assert Path(entry["args"][0]).is_file() and "render_song" in done.stderr


@pytest.mark.parametrize("app", ["codex", "claude"])
def test_registering_keeps_an_existing_entry(monkeypatch, tmp_path, app):
    config = tmp_path / "config.toml"
    config.write_text('model = "x"\n\n[mcp_servers.lnae]\ncommand = "py"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    calls, answer = [], {}

    def run(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, answer["code"], stdout=answer.get("text", ""))

    monkeypatch.setattr(setup.shutil, "which", lambda name: name)
    monkeypatch.setattr(setup.subprocess, "run", run)
    answer.update(code=1)
    setup.register(app, ["py", "server.py"])
    assert calls[-1][1:3] == ["mcp", "add"] and calls[-1][-3:] == ["--", "py", "server.py"]
    assert ("tool_timeout_sec = 1800" in config.read_text(encoding="utf-8")) == (app == "codex")
    calls.clear()
    answer.update(code=0, text="args: server.py")
    assert "already" in setup.register(app, ["py", "server.py"])
    answer.update(text="args: other.py")
    with pytest.raises(RuntimeError, match="left alone"):
        setup.register(app, ["py", "server.py"])
    assert all(call[2] == "get" for call in calls)
