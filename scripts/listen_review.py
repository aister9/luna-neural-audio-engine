"""Ask a listening AI which of two renders is better, twice with the order swapped, through the Codex app.

This SENDS BOTH RECORDINGS TO OPENAI under your own ChatGPT login. Nothing is sent without --yes.
Listeners tend to prefer one position, so a version wins only if it wins in both orders.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

QUESTION = """Two versions of one piece of music, played by small neural synthesisers. What it is meant to be: {about}
The first recording is A, the second is B. You are not told how they differ, and neither is claimed to be better.
You have no tools; judge only by listening. Answer in {language}.
1. The differences you hear, with timestamps. If you hear none for an aspect, say so.
2. For drums, solo instruments, choir or pads, clarity of the low register, structure, fit to the purpose and overall:
   score A and B from 0 to 10 with one decimal, and your confidence.
3. The three most harmful problems of the better version, with timestamps and exact fixes.
4. Anything that is worse in the better version.
Do not invent differences. End with one line of JSON: {{"A": overall score, "B": overall score}}"""


class Codex:
    """The JSON protocol of `codex app-server`, in a thread that may neither run commands nor use the web."""

    def __init__(self, exe: str) -> None:
        self.process = subprocess.Popen([exe, "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=lambda: [self.lines.put(line) for line in self.process.stdout], daemon=True).start()
        self.count = 0

    def send(self, message: dict) -> None:
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def messages(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            try:
                message = json.loads(self.lines.get(timeout=5))
            except queue.Empty:
                if self.process.poll() is not None:
                    raise RuntimeError("Codex ended") from None
                continue
            if "method" in message and "id" in message:  # it asks for a permission: refuse
                self.send({"id": message["id"], "error": {"code": -32601, "message": "not available"}})
                continue
            yield message
        raise TimeoutError("Codex did not answer in time")

    def call(self, method: str, params: dict) -> dict:
        self.count += 1
        self.send({"method": method, "params": params, "id": self.count})
        for message in self.messages(60):
            if message.get("id") == self.count:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
        raise AssertionError

    def listen(self, model: str, effort: str, text: str, first: Path, second: Path) -> str:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as empty:
            thread = self.call("thread/start", {
                "model": model, "ephemeral": True, "cwd": empty, "sandbox": "read-only", "approvalPolicy": "never",
                "config": {"model_reasoning_effort": effort, "features": {"shell_tool": False},
                           "web_search": "disabled"},
                "baseInstructions": "You are an experienced game music producer who reviews recordings by listening.",
                "developerInstructions": "Be honest and specific. Separate what you hear from what you infer."})
            self.call("turn/start", {"threadId": thread["thread"]["id"], "model": model, "effort": effort, "input": [
                {"type": "text", "text": text},
                {"type": "text", "text": "Recording A:"}, {"type": "localAudio", "path": str(first)},
                {"type": "text", "text": "Recording B:"}, {"type": "localAudio", "path": str(second)}]})
            answer = []
            for message in self.messages(3000):
                item = message.get("params", {}).get("item", {})
                if message.get("method") == "item/completed" and item.get("type") == "agentMessage":
                    answer.append(item["text"])
                if message.get("method") == "turn/completed":
                    break
        if not answer:
            raise RuntimeError("no answer; the model may not accept audio")
        return "\n\n".join(answer)


def scores(answer: str) -> tuple[float, float]:
    found = re.findall(r'\{\s*"A"\s*:\s*([\d.]+)\s*,\s*"B"\s*:\s*([\d.]+)\s*\}', answer)
    if not found:
        raise ValueError("the answer has no scores in the agreed form")
    return float(found[-1][0]), float(found[-1][1])


def verdict(old_first: tuple[float, float], new_first: tuple[float, float]) -> str:
    """`old_first` holds (old, new) from the first order, `new_first` (new, old) from the swapped one."""
    gains = old_first[1] - old_first[0], new_first[0] - new_first[1]
    text = f"new minus old: {gains[0]:+.1f} heard second, {gains[1]:+.1f} heard first"
    if min(gains) > 0:
        return f"The new version is better ({text})"
    if max(gains) < 0:
        return f"The old version is better ({text})"
    return f"Undecided: the order decided, not the music ({text})"


def find_codex() -> str | None:
    if os.environ.get("LNAE_CODEX"):
        return os.environ["LNAE_CODEX"]
    if sys.platform == "win32":  # the desktop app from the Store; its version is part of the path
        found = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-AppxPackage OpenAI.Codex).InstallLocation"], capture_output=True, text=True)
        exe = Path(found.stdout.strip() or ".") / "app" / "resources" / "codex.exe"
        if exe.exists():
            return str(exe)
    return shutil.which("codex")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--about", required=True, help="what the music is meant to be")
    parser.add_argument("--out", type=Path, default=Path("runs/review"))
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="max")
    parser.add_argument("--language", default="Korean")
    parser.add_argument("--yes", action="store_true", help="agree to send both recordings to OpenAI")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    exe = find_codex()
    if not exe:
        sys.exit("Codex was not found; set LNAE_CODEX to its path")
    if not args.yes:
        sys.exit(f"This would send {args.old.name} and {args.new.name} to OpenAI. Add --yes to agree.")
    text = QUESTION.format(about=args.about, language=args.language)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for order in (args.old, args.new), (args.new, args.old):
        codex = Codex(exe)
        try:
            codex.call("initialize", {"clientInfo": {"name": "lnae", "title": "lnae", "version": "1"},
                                      "capabilities": {"experimentalApi": True}})
            codex.send({"method": "initialized", "params": {}})
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:  # the names must not tell which one is new
                copies = [Path(shutil.copy(path, Path(folder) / f"{name}.wav")) for path, name in zip(order, "AB")]
                answer = codex.listen(args.model, args.effort, text, *copies)
        finally:
            codex.process.kill()
            codex.process.wait()
        name = f"{args.old.stem}__{args.new.stem}_{len(results) + 1}.md"
        (args.out / name).write_text(f"A = {order[0].name}, B = {order[1].name}\n\n{answer}\n", encoding="utf-8")
        results.append(scores(answer))
        print(f"{args.out / name}: A {results[-1][0]}, B {results[-1][1]}", flush=True)
    print(verdict(*results))


if __name__ == "__main__":
    main()
