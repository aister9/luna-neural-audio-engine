"""Files that game engines can loop: WAV with a `smpl` chunk, and Ogg Vorbis with LOOPSTART and LOOPLENGTH."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path


def add_loop(path: Path, start: int, end: int, rate: int) -> None:
    """Append a `smpl` chunk that loops samples `start` to `end` (exclusive) forever."""
    data = path.read_bytes()
    sampler = struct.pack("<9I", 0, 0, round(1e9 / rate), 60, 0, 0, 0, 1, 0)
    sampler += struct.pack("<6I", 0, 0, start, end - 1, 0, 0)  # the format's end is inclusive
    data += b"\0" * (len(data) % 2) + b"smpl" + struct.pack("<I", len(sampler)) + sampler
    path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])


def find_ffmpeg() -> str | None:
    """LNAE_FFMPEG, or ffmpeg on the PATH. Without it only WAV files are written."""
    return os.environ.get("LNAE_FFMPEG") or shutil.which("ffmpeg")


def write_ogg(wav: Path, ffmpeg: str, loop: tuple[int, int] | None = None, quality: int = 6) -> Path:
    """Encode next to the WAV file. `loop` is (start, length) in samples, as RPG Maker and others read it."""
    out = wav.with_suffix(".ogg")
    tags = ["-metadata", f"LOOPSTART={loop[0]}", "-metadata", f"LOOPLENGTH={loop[1]}"] if loop else []
    done = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(wav), "-c:a", "libvorbis", "-q:a", str(quality),
                           *tags, str(out)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode:
        raise RuntimeError(f"ffmpeg failed: {done.stderr[-500:]}")
    return out
