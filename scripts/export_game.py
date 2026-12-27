"""Write the files a game needs from a score: seamless loop, layers, cues and credits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from lnae.composition.score import ScoreError
from lnae.composition.studio import Studio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("--loudness", type=float, default=-16.0, help="LUFS; use one value for a whole game")
    parser.add_argument("--device", help="cuda or cpu")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)  # fastest while other programs use the processor, and kind to them
    try:
        print(Studio(Path(__file__).resolve().parents[1], device=args.device).export(
            args.score.read_text(encoding="utf-8"), args.loudness))
    except ScoreError as error:
        sys.exit(f"The score has errors:\n{error}")


if __name__ == "__main__":
    main()
