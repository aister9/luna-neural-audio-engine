"""Start the LNAE MCP server on stdin and stdout. LLM apps launch this; see docs/LLM.md."""

from __future__ import annotations

import io
import sys
from pathlib import Path

from lnae.composition.server import serve
from lnae.composition.studio import Studio


def main() -> None:
    out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")
    lines = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    sys.stdout = sys.stderr  # anything printed by accident must not corrupt the protocol
    serve(Studio(Path(__file__).resolve().parents[1]), lines, out)


if __name__ == "__main__":
    main()
