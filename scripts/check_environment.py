"""Verify the local environment. Exits non-zero if a requirement is not met."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lnae.environment import inspect_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args()
    report = inspect_environment(Path(__file__).resolve().parent)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1

    print(f"Python        {report.python}  ({report.platform})")
    for name, version in report.dependencies.items():
        print(f"{name:<13} {version or 'MISSING'}")
    print(f"CUDA          available={report.cuda_available}  build={report.torch_cuda_build}")
    for key, value in report.gpu.items():
        print(f"  {key:<22} {value:.3g}" if isinstance(value, float) else f"  {key:<22} {value}")
    print(f"RAM           {report.ram_gib:.1f} GiB" if report.ram_gib else "RAM           unknown")
    print(f"Disk free     {report.disk_free_gib:.1f} GiB")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for problem in report.problems:
        print(f"PROBLEM: {problem}")
    print("RESULT: OK" if report.ok else "RESULT: FAILED")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
