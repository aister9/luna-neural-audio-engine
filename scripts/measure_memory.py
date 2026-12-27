"""Render or export a score and report the peak memory of the whole process (Windows)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import tempfile
import threading
import time
from ctypes import wintypes
from pathlib import Path


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "pagefile", "peak_pagefile")]


def used_mb() -> float:
    """RAM of this process at the moment (working set)."""
    counters, kernel = Counters(), ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    ask = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    ask.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    ask(kernel.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters))
    return counters.now / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--device", default="cpu", help="cuda or cpu")
    parser.add_argument("--export", action="store_true", help="the files for a game instead of one song")
    args = parser.parse_args()
    import torch

    from lnae.composition.studio import Studio

    torch.set_num_threads(2)
    libraries, peak, done = used_mb(), [0.0], threading.Event()

    def watch() -> None:
        while not done.wait(0.01):
            peak[0] = max(peak[0], used_mb())

    watcher = threading.Thread(target=watch)
    watcher.start()
    clock = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as songs:
            studio = Studio(Path(__file__).resolve().parents[1], Path(songs), args.device)
            (studio.export if args.export else studio.render)(args.score.read_text(encoding="utf-8"))
    finally:
        done.set()
        watcher.join()
    print(f"{args.score.stem} on {args.device}: peak RAM {peak[0]:.0f} MB, of which {libraries:.0f} MB are PyTorch before "
          f"any work; {time.perf_counter() - clock:.0f} s")
    if args.device == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MB in tensors, "
              f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MB reserved, plus what the driver takes for the process")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
