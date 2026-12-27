"""Play a score (see docs/LLM.md) and write a new WAV version to runs/songs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lnae.composition.score import ScoreError
from lnae.composition.studio import Studio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path, help="a .yaml score, such as examples/lantern_waltz.yaml")
    parser.add_argument("--device", help="cuda or cpu; default: cuda if there is one")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(Studio(Path(__file__).resolve().parents[1], device=args.device).render(args.score.read_text(encoding="utf-8")))
    except ScoreError as error:
        sys.exit(f"The score has errors:\n{error}")


if __name__ == "__main__":
    main()
