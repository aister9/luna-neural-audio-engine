"""Local environment inspection. Every value is measured, never assumed."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

GIB = 1024**3
DEPENDENCIES = ("torch", "numpy", "pyyaml", "matplotlib", "pytest")


@dataclass
class EnvironmentReport:
    python: str
    platform: str
    dependencies: dict[str, str | None]
    cuda_available: bool
    torch_cuda_build: str | None
    ram_gib: float | None
    disk_free_gib: float
    gpu: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def total_ram_gib() -> float | None:
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total / GIB
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (ValueError, OSError):
        return None


def gpu_load() -> dict[str, float] | None:
    """Whole-GPU utilisation and memory (all processes), or None without nvidia-smi."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        util, used, total = (float(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {"utilization_pct": util, "memory_used_mib": used, "memory_total_mib": total}


def exercise_cuda() -> float:
    """Run matmul, FFT and backward on the GPU; return max error against the CPU."""
    generator = torch.Generator().manual_seed(0)
    cpu = torch.randn(128, 128, generator=generator)
    results = []
    for device in ("cpu", "cuda"):
        x = cpu.to(device, copy=True).requires_grad_()
        torch.fft.rfft(x @ x.T / 128).abs().mean().backward()
        assert x.grad is not None
        results.append(x.grad.cpu())
    return float((results[0] - results[1]).abs().max())


def inspect_environment(path: Path, min_disk_gib: float = 20.0) -> EnvironmentReport:
    versions: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    report = EnvironmentReport(
        python=platform.python_version(),
        platform=platform.platform(),
        dependencies=versions,
        cuda_available=torch.cuda.is_available(),
        torch_cuda_build=torch.version.cuda,
        ram_gib=total_ram_gib(),
        disk_free_gib=shutil.disk_usage(path).free / GIB,
    )
    report.problems += [f"missing dependency: {n}" for n, v in versions.items() if v is None]
    if sys.version_info[:2] != (3, 11):
        report.problems.append(f"Python 3.11 required, found {report.python}")
    if report.disk_free_gib < min_disk_gib:
        report.problems.append(f"only {report.disk_free_gib:.1f} GiB free disk")

    if not report.cuda_available:
        report.problems.append("CUDA is not available to PyTorch")
        return report

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    arch = f"sm_{props.major}{props.minor}"
    report.gpu = {
        "name": props.name,
        "architecture": arch,
        "architecture_in_build": arch in torch.cuda.get_arch_list(),
        "vram_total_gib": total / GIB,
        "vram_free_gib": free / GIB,
        "load": gpu_load(),
    }
    try:
        report.gpu["cpu_gpu_max_error"] = error = exercise_cuda()
        if error > 1e-5:
            report.problems.append(f"GPU disagrees with CPU by {error:.2e}")
    except RuntimeError as exc:
        report.problems.append(f"CUDA kernels failed: {exc}")
    load = report.gpu["load"]
    if load and load["utilization_pct"] > 20:
        report.warnings.append(
            f"GPU is already {load['utilization_pct']:.0f}% busy; timings will be contended"
        )
    return report
