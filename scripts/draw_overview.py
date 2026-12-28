"""Draw the two figures of the README (docs/figures/*.svg). Every curve and number comes from a shipped instrument."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from lnae.datasets.synthetic import NoteSegment
from lnae.dsp import synthesize
from lnae.models.common import count_parameters
from lnae.training.trainer import load_instrument

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, TEAL, ORANGE = "#0b1f3a", "#f3f5f7", "#7fd3c2", "#f7c56b"
TEAL_DARK, ORANGE_DARK, TEAL_LIGHT, ORANGE_LIGHT = "#0f8a72", "#d98a00", "#e6f6f2", "#fdf1dc"


class Drawing:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
            f'font-family="Segoe UI, Helvetica, Arial, sans-serif" fill="{INK}">', f"<title>{title}</title>",
            f'<rect width="{width}" height="{height}" rx="16" fill="#ffffff"/>']

    def box(self, x: float, y: float, w: float, h: float, fill: str = "#ffffff", line: str = INK, r: float = 12) -> None:
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{line}" '
                          'stroke-width="2.5"/>')

    def text(self, x: float, y: float, words: str, size: int = 20, bold: bool = False, colour: str = INK,
             anchor: str = "middle") -> None:
        for i, line in enumerate(words.split("\n")):
            self.parts.append(f'<text x="{x}" y="{y + i * size * 1.25:.1f}" font-size="{size}" fill="{colour}" '
                              f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{line}</text>')

    def line(self, points: list[tuple[float, float]], colour: str = INK, width: float = 2.5, opacity: float = 1) -> None:
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{width}" '
                          f'stroke-linejoin="round" opacity="{opacity}"/>')

    def arrow(self, *points: tuple[float, float], colour: str = INK) -> None:
        (x0, y0), (x, y) = points[-2:]
        away = math.hypot(x - x0, y - y0)
        dx, dy = (x - x0) / away, (y - y0) / away
        self.line([*points[:-1], (x - 10 * dx, y - 10 * dy)], colour, 3)
        a, b = (x - 15 * dx - 8 * dy, y - 15 * dy + 8 * dx), (x - 15 * dx + 8 * dy, y - 15 * dy - 8 * dx)
        self.parts.append(f'<polygon points="{x},{y} {a[0]:.1f},{a[1]:.1f} {b[0]:.1f},{b[1]:.1f}" fill="{colour}"/>')

    def dot(self, x: float, y: float, r: float, fill: str) -> None:
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{INK}" stroke-width="2"/>')

    def curve(self, values: torch.Tensor, x: float, y: float, w: float, h: float, low: float, high: float,
              colour: str = INK, width: float = 2.5, opacity: float = 1) -> None:
        """Values from left to right in the frame x, y, w, h; `low` is at the bottom."""
        level = ((values - low) / (high - low)).clamp(0, 1).tolist()
        self.line([(x + w * i / (len(level) - 1), y + h * (1 - v)) for i, v in enumerate(level)], colour, width, opacity)

    def save(self, path: Path) -> None:
        path.write_text("\n".join([*self.parts, "</svg>"]) + "\n", encoding="utf-8", newline="\n")


def pipeline(levels: torch.Tensor, audio: torch.Tensor, facts: dict) -> Drawing:
    d = Drawing(1640, 625, "LNAE turns a score into sound: a FourierKAN sets levels, a DSP engine makes the audio")
    d.text(40, 62, "LNAE", 44, True, anchor="start")
    d.text(168, 60, "from a written score to a finished song", 24, anchor="start")
    top, height, middle = 120, 220, 230
    for shift in (24, 12, 0):
        d.box(30 + shift, top + 24 - shift, 165, height - 24)
    d.text(112, 185, "Score", 25, True)
    d.text(112, 220, "YAML text,\nwritten by an LLM\nover MCP", 18)
    d.box(270, top, 220, height, TEAL)
    d.text(380, 175, "FourierKAN", 29, True)
    d.text(380, 215, "one small network\nper instrument,\nasked "
           f"{facts['rate']} times\nper second", 19)
    d.box(550, top, 230, height, GREY)
    d.text(665, 155, "Levels", 25, True)
    for k in (15, 7, 3, 1, 0):
        d.curve(levels[:, k], 570, 170, 190, 110, -90, float(levels.max()), TEAL_DARK, 2.5, 1 - 0.05 * k)
    d.text(665, 306, f"{facts['harmonics']} harmonics\n+ {facts['bands']} noise bands", 18)
    d.box(840, top, 180, height, GREY)
    d.text(930, 170, "Performance", 25, True)
    d.text(930, 210, "note lengths,\nlegato, vibrato,\nsections of\nmany players", 18)
    d.box(1080, top, 190, height, ORANGE)
    d.text(1175, 175, "DSP engine", 27, True)
    d.text(1175, 215, "sine waves\n+ filtered noise\nat 44.1 kHz", 19)
    d.box(1330, top, 130, height, GREY)
    d.text(1395, 185, "Mixer", 25, True)
    d.text(1395, 220, "pan,\nroom,\nmaster", 18)
    d.text(1566, 170, "WAV", 25, True)
    # One bar per column: the loudest sample inside it.
    peaks = audio[: len(audio) // 44 * 44].reshape(44, -1).abs().amax(1)
    for i, peak in enumerate((peaks / peaks.max() * 48).tolist()):
        d.line([(1522 + 2 * i, middle - peak), (1522 + 2 * i, middle + peak)], INK, 1.6)
    for a, b in ((219, 268), (490, 548), (780, 838), (1020, 1078), (1270, 1328), (1460, 1516)):
        d.arrow((a, middle), (b, middle))
    low = 425
    d.box(235, low, 290, 120, TEAL_LIGHT, TEAL_DARK)
    d.text(380, low + 40, f"Learned from recordings:\n{facts['networks']} instruments, about 2 MB\n"
           f"each ({facts['parameters']:,} numbers)", 18)
    d.arrow((380, low), (380, top + height + 4), colour=TEAL_DARK)
    d.box(550, low, 250, 120, "#ffffff")
    d.text(675, low + 40, "Choirs use no network:\nMRI scans of throats give\nthe levels by calculation", 18)
    d.arrow((665, low), (665, top + height + 4))
    d.box(1070, low, 210, 120, ORANGE_LIGHT, ORANGE_DARK)
    d.text(1175, low + 40, "Not learned:\nfixed signal\nprocessing", 18)
    d.arrow((1175, low), (1175, top + height + 4), colour=ORANGE_DARK)
    d.box(1305, low, 180, 120, "#ffffff")
    d.text(1395, low + 40, "Drums, timpani:\nno network,\nsynthesised", 18)
    d.arrow((1395, low), (1395, top + height + 4))
    d.text(820, 598, "The network never makes a waveform. It only says how loud each part of the sound is; no recording is played back.",
           20)
    return d


def network(model, levels: torch.Tensor, facts: dict, title: str) -> Drawing:
    d = Drawing(1640, 760, "Inside an instrument: a FourierKAN with a learned curve on every connection")
    d.text(40, 62, "Inside an instrument: FourierKAN", 38, True, anchor="start")
    names = ("time", "pitch", "velocity", "time since release")
    inputs = [(230, 170 + 80 * i) for i in range(4)]
    columns = [[(x, 140 + 60 * i) for i in range(6)] for x in (420, 600, 780)]
    outputs = [(960, 170), (960, 290), (960, 410)]
    layer = model.network.layers[0]
    order = len(layer.k)
    weight = layer.weight.detach().reshape(facts["width"], 4, 2, order)  # node, input, cos or sin, k
    node, source = divmod(int(weight[..., 1:].square().sum((2, 3)).argmax()), 4)
    chosen = (inputs[source], columns[0][1])
    for left, right in zip([inputs, *columns], [*columns, outputs], strict=True):
        for a in left:
            for b in right:
                d.line([a, b], TEAL_DARK, 1.2, 0.35)
    d.line(list(chosen), ORANGE_DARK, 5)
    for (x, y), name in zip(inputs, names, strict=True):
        d.dot(x, y, 14, "#ffffff")
        d.text(x - 26, y + 6, name, 19, anchor="end")
    for column in columns:
        for x, y in column:
            d.dot(x, y, 12, TEAL)
        d.text(column[0][0], 484, f"{facts['width']} nodes", 19, True)
    d.text(230, 484, "4 inputs", 19, True)
    for (x, y), words in zip(outputs, (f"{facts['harmonics']} harmonics", "1 loudness curve", f"{facts['bands']} noise bands"),
                             strict=True):
        d.dot(x, y, 14, ORANGE)
        d.text(x + 26, y + 6, words, 19, anchor="start")
    d.text(960, 484, f"{facts['outputs']} outputs", 19, True)

    # A real edge of the first layer: the one whose higher waves matter most.
    x = torch.linspace(-math.pi / 2, math.pi / 2, 160)
    waves = torch.stack([torch.cos(x[:, None] * layer.k), torch.sin(x[:, None] * layer.k)])  # [2, x, k]
    terms = torch.einsum("sk,sxk->kx", weight[node, source], waves)
    total, reach = terms.sum(0), 1.1 * float(torch.maximum(terms.abs().max(), terms.sum(0).abs().max()))
    d.box(40, 520, 930, 215, ORANGE_LIGHT, ORANGE_DARK)
    d.text(64, 556, "Every connection is a learned curve, not a single weight", 22, True, anchor="start")
    d.text(64, 598, "f(x) = Σ aₖ cos(kx) + bₖ sin(kx)", 23, anchor="start")
    d.text(64, 636, f"k = 1 … {order}: {2 * order} numbers per connection,\nfound in training. Nodes only add up.\n"
           "Right: the orange connection above.", 18, anchor="start")
    d.box(480, 575, 180, 135, "#ffffff", ORANGE_DARK, 6)
    d.box(750, 575, 180, 135, "#ffffff", ORANGE_DARK, 6)
    for term, colour in zip(terms, ("#0f8a72", "#3d6fb6", "#9a5bb5", "#7b8794", "#444444", "#999999"), strict=False):
        d.curve(term, 480, 575, 180, 135, -reach, reach, colour, 2.5)
    d.curve(total, 750, 575, 180, 135, -reach, reach, ORANGE_DARK, 4)
    d.text(570, 729, f"{order} waves", 16)
    d.text(840, 729, "their sum, f(x)", 16)
    d.arrow((672, 642), (738, 642))

    d.box(1180, 110, 425, 625, GREY)
    d.text(1392, 146, "What comes out", 22, True)
    d.text(1392, 172, title, 17)
    top = float(levels.max())
    d.box(1215, 195, 360, 200, "#ffffff", INK, 6)
    for k, colour in zip((15, 7, 3, 1, 0), ("#c5e8e0", "#9fdacb", "#66bfa9", "#2f9c85", "#0b5f4f"), strict=True):
        d.curve(levels[:, k], 1215, 195, 360, 200, top - 80, top + 5, colour, 3)
    d.text(1392, 418, "levels of harmonics 1, 2, 4, 8, 16 over the first 2 s", 16)
    d.box(1215, 445, 360, 240, "#ffffff", INK, 6)
    now = levels[len(levels) // 3]
    count = int((now > top - 90).nonzero().max()) + 1
    for k in range(count):
        x0, tall = 1222 + 346 * k / count, max(0.0, float((now[k] - top + 80) / 85)) * 235
        d.line([(x0, 684), (x0, 684 - tall)], TEAL_DARK, max(1.5, 250 / count))
    d.text(1392, 710, f"harmonics 1 to {count} at one moment", 16)
    return d


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    model = load_instrument(ROOT / "weights" / "cello44.pt")[0].eval()
    synth, config = model.synth, model.config
    frames = 2 * synth.control_rate + 1
    # Held for 3 s like the notes it learned from; the figure shows the first 2 s.
    note = NoteSegment(pitch=torch.tensor([48.0]), velocity=torch.tensor([90.0]), gate=torch.tensor([3.0]),
                       start_frame=torch.tensor([0]), n_frames=frames)
    with torch.no_grad():
        params = model.predict(note)
        noise = torch.randn(1, (frames - 1) * synth.hop, generator=torch.Generator().manual_seed(0)) * 0.1
        audio = synthesize(params, noise, synth)[0][0]
    levels = 20 * torch.log10(params.harmonics[0] * params.envelope[0, :, None] + 1e-6)
    facts = {"rate": synth.control_rate, "harmonics": synth.n_harmonics, "bands": synth.n_noise_bands,
             "outputs": synth.n_harmonics + synth.n_noise_bands + 1, "width": config.width,
             "parameters": count_parameters(model), "networks": len(list((ROOT / "weights").glob("*.pt")))}
    out = ROOT / "docs" / "figures"
    out.mkdir(exist_ok=True)
    pipeline(levels, audio, facts).save(out / "overview-pipeline.svg")
    network(model, levels, facts, "cello, C3, velocity 90, straight from the network").save(out / "fourier-kan.svg")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
