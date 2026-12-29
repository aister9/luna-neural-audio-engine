"""A minimal MCP server over stdio, so that LLM apps can write songs for LNAE.

Speaks both protocol eras: the `initialize` handshake (2025-11-25 and earlier) and
per-request metadata (2026-07-28). Only tools are offered. Nothing listens on the network.
"""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Callable
from typing import Any, TextIO

from lnae.composition.score import ScoreError
from lnae.composition.studio import Studio

MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
SERVER = {"name": "lnae", "version": "0.1.0"}
MAX_SCORE = 500_000
INSTRUCTIONS = """\
LNAE plays text scores on its own neural instruments and writes WAV files on this computer.
To make a song: call score_guide once; plan the mood, key, tempo, form and where the tension peaks;
write the score section by section; call check_score and fix the errors and any warning you did not
intend; then call render_song and give the user the path of the WAV file. You cannot hear the
result, so ask the user what to change and render a new version. For game music read style_guide first, set `loop` and
`layer` (see score_guide), and call export_for_game when the user likes the song."""

SCORE_INPUT = {
    "type": "object",
    "properties": {"score": {"type": "string", "description": "The complete YAML score, see score_guide"}},
    "required": ["score"], "additionalProperties": False,
}
TOOLS = [
    {"name": "score_guide", "description": "The score format and the available instruments with their "
     "ranges. Read it before writing a score.",
     "inputSchema": {"type": "object", "additionalProperties": False}},
    {"name": "style_guide", "description": "How to write common kinds of game music: boss, battle, town, dungeon, "
     "stingers, loops and layers; also artcore, vocal synth rock and pop, and how to mix. Read it before writing any of these.",
     "inputSchema": {"type": "object", "additionalProperties": False}},
    {"name": "check_score", "description": "Check a score without playing it: errors with their place, "
     "range, clashes, repetition and length.", "inputSchema": SCORE_INPUT},
    {"name": "render_song", "description": "Play a score and write a new numbered WAV file. Returns its "
     "path and the loudness of each section.", "inputSchema": SCORE_INPUT},
    {"name": "export_for_game", "description": "Write a folder of game files for a finished score: seamless "
     "loop, one file per layer, WAV and Ogg, bar times for transitions, and credits. Use it once the user "
     "likes the song.", "inputSchema": SCORE_INPUT},
]


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.body = {"code": code, "message": message, **({} if data is None else {"data": data})}


def call_tool(studio: Studio, params: dict) -> dict:
    name, arguments = params.get("name"), params.get("arguments") or {}
    tools: dict[str, Callable[[], str]] = {
        "score_guide": studio.guide,
        "style_guide": studio.styles,
        "check_score": lambda: studio.check(arguments["score"]),
        "render_song": lambda: studio.render(arguments["score"]),
        "export_for_game": lambda: studio.export(arguments["score"]),
    }
    if name not in tools:
        raise RpcError(-32602, f"unknown tool: {name}")
    failed = False
    if name not in ("score_guide", "style_guide") and not isinstance(arguments.get("score"), str):
        text, failed = "`score` must be the YAML score as text", True
    elif len(arguments.get("score", "")) > MAX_SCORE:
        text, failed = "the score is too long", True
    else:
        try:
            text = tools[name]()
        except ScoreError as error:  # the model can correct these itself
            text, failed = f"The score has errors:\n{error}", True
        except Exception as error:  # keep serving, and show the reason
            traceback.print_exc(file=sys.stderr)
            text, failed = f"LNAE failed: {type(error).__name__}: {error}", True
    return {"content": [{"type": "text", "text": text}], "isError": failed}


def handle(studio: Studio, method: str, params: dict) -> dict:
    version = (params.get("_meta") or {}).get(VERSION_KEY)
    if version is not None and version != MODERN:
        raise RpcError(-32022, "Unsupported protocol version", {"supported": [MODERN], "requested": version})
    modern = version is not None
    cache = {"ttlMs": 3_600_000, "cacheScope": "public"} if modern else {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in LEGACY else LEGACY[0], "capabilities": {"tools": {}},
                "serverInfo": SERVER, "instructions": INSTRUCTIONS}
    if method == "server/discover" and modern:
        result = {"supportedVersions": [MODERN], "capabilities": {"tools": {}},
                  "instructions": INSTRUCTIONS, **cache}
    elif method == "tools/list":
        result = {"tools": TOOLS, **cache}
    elif method == "tools/call":
        result = call_tool(studio, params)
    elif method == "ping":
        result = {}
    else:
        raise RpcError(-32601, f"method not found: {method}")
    if modern:
        result |= {"resultType": "complete", "_meta": {"io.modelcontextprotocol/serverInfo": SERVER}}
    return result


def serve(studio: Studio, lines: TextIO, out: TextIO) -> None:
    """Answer one JSON-RPC message per line until the input closes."""
    for line in lines:
        if not line.strip():
            continue
        reply: dict[str, Any] = {"jsonrpc": "2.0"}
        try:
            message = json.loads(line)
            if not isinstance(message, dict) or not isinstance(message.get("method"), str):
                raise RpcError(-32600, "invalid request")
            if "id" not in message:
                continue  # a notification; calls run one at a time, so cancelling has no effect
            reply["id"] = message["id"]
            params = message.get("params") or {}
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object")
            reply["result"] = handle(studio, message["method"], params)
        except json.JSONDecodeError:
            reply |= {"id": None, "error": {"code": -32700, "message": "parse error"}}
        except RpcError as error:
            reply |= {"id": reply.get("id"), "error": error.body}
        out.write(json.dumps(reply) + "\n")  # ASCII only, so no newline or encoding surprises
        out.flush()
