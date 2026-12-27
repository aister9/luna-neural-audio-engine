"""Lets a training run in the background of a computer that somebody is using."""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

import torch

PAUSE = Path("runs/PAUSE")  # while this file exists, shared trainings wait


def step_back(vram_gb: float, threads: int = 2) -> None:
    """Cap this process's GPU memory and CPU threads, and let every other program go first.

    Going over the cap raises an out-of-memory error here instead of slowing the desktop down.
    """
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb * 2**30 / total))
    torch.set_num_threads(threads)
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)  # below normal
    else:
        os.nice(10)


class Pace:
    """Called after every step: keeps the GPU busy for only `share` of the time, and waits while paused."""

    def __init__(self, share: float, pause: Path = PAUSE) -> None:
        if not 0 < share <= 1:
            raise ValueError("the GPU share must be above 0 and at most 1")
        self.share, self.pause = share, pause
        self._since = time.perf_counter()

    def __call__(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        busy = time.perf_counter() - self._since
        time.sleep(min(1.0, busy * (1 / self.share - 1)))
        if self.pause.exists():
            print(f"paused; delete {self.pause} to go on", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # gives nearly all of the memory back
            while self.pause.exists():
                time.sleep(2)
        self._since = time.perf_counter()
