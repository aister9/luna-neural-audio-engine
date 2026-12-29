"""Copy what playing needs from trained runs into weights/, or research/weights/ if the data forbids selling. Git keeps only the first.
The weights stay bit for bit the same.
Noise bands that ran away in training get a correction beside them (`lnae.training.repair`).

Without names, only the tables in their README.md are written again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lnae.training.motion import measure_motion
from lnae.training.repair import noise_repair
from lnae.training.trainer import load_instrument

FREE, RESEARCH = Path("weights"), Path("research/weights")
KEPT = ("model", "config", "synth", "provenance", "step")  # not the optimizer, two thirds of a checkpoint
HEAD = """# Trained instruments, cleared for commercial use

Weights for playing only: no recordings, and no optimizer state to continue training. `instruments.yaml` says how each is
played. Written by `scripts/publish_weights.py`.

They inherit the terms of the recordings they learned from ([details](../docs/DATA_LICENSES.md)). Whoever passes on
the weights or music made with them must keep these credits:

- **TinySOL 6.0**, CC BY 4.0: Cella et al., Ircam, https://zenodo.org/records/3685367
- **VSCO 2 Community Edition**, CC0 1.0: Versilian Studios / Sam Gossner, Simon Dalzell.
- **Versilian Community Sample Library**, **FreePats** (Electric Guitar FSBS) and **Meta Open Sound**, CC0 1.0: no credit required, given gladly.

Files marked "measured" hold the partials of struck and plucked notes, found by `scripts/model_struck.py` without training.

The choirs have no weights: `lnae.models.vocal_tract` computes them.

"""
RESEARCH_HEAD = """# Trained instruments, research use only

Learned from **NSynth**, CC BY 4.0: Engel et al., "Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders", 2017,
arXiv:1704.01279. The notes come from commercial sample libraries whose terms are not known, so do not sell music made with
these weights ([details](../../docs/DATA_LICENSES.md)). **The weights are not distributed.** To make them, download NSynth
validation and test, unpack them into `data/`, then run `scripts/train_instruments.py` and
`scripts/publish_weights.py NAME`. `research/instruments.yaml` says how each is played; scores need `purpose: research`.
The rest of LNAE works without the folder `research/`. Written by `scripts/publish_weights.py`.

"""
TABLE = "| File | Learned from | License | Steps |\n|---|---|---|---|\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="NAME is read from runs/NAME_play/last.pt")
    parser.add_argument("--motion", nargs="*", default=[], help="measure only how the partials move, for these published instruments")
    args = parser.parse_args()
    for name in args.motion:
        path = FREE / f"{name}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        notes = torch.load(state["config"]["data"], map_location="cpu", weights_only=True)["notes"]
        state["motion"] = measure_motion(load_instrument(path)[0], notes)
        torch.save(state, path)
        found = state["motion"]
        print(name, "not held" if found is None else f"partials 1 to 8, 4 to 30 Hz: {float(found['own'][1:3, :8].square().sum(0).sqrt().mean()):.2f} dB, "
              f"together {float(found['common'][1]):.2f}, vibrato {float(found['body']):.2f} dB per cent", flush=True)
    for name in args.names:
        state = torch.load(Path("runs") / f"{name}_play" / "last.pt", map_location="cpu", weights_only=True)
        kept = {key: state[key] for key in KEPT}
        model = load_instrument(Path("runs") / f"{name}_play" / "last.pt")[0]
        repair = noise_repair(model, torch.load(state["config"]["data"], map_location="cpu", weights_only=True)["notes"])
        if repair.any():
            kept["noise_repair"] = repair.half()
            print(f"{name}: noise bands {(repair < 0).any(0).nonzero()[:, 0].tolist()} turned down by up to {-float(repair.min()):.0f} dB")
        kept["motion"] = measure_motion(model, torch.load(state["config"]["data"], map_location="cpu", weights_only=True)["notes"])
        out = FREE if kept["provenance"]["commercial_use"] else RESEARCH
        out.mkdir(parents=True, exist_ok=True)
        torch.save(kept, out / f"{name}.pt")
    for out, head in ((FREE, HEAD), (RESEARCH, RESEARCH_HEAD)):
        rows = []
        for path in sorted(out.glob("*.pt")):
            state = torch.load(path, map_location="cpu", weights_only=True)
            origin = state["provenance"]
            if origin["commercial_use"] != (out == FREE):
                raise SystemExit(f"{path} is in the wrong folder: commercial use is {origin['commercial_use']}")
            rows.append(f"| {path.name} | {origin['dataset']} | {origin['license']} | {format(state['step'], ',') if 'step' in state else 'measured'} |")
        if rows:
            (out / "README.md").write_text(head + TABLE + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
            print(f"{len(rows)} instruments, {sum(p.stat().st_size for p in out.glob('*.pt')) / 1e6:.0f} MB in {out}")


if __name__ == "__main__":
    main()
