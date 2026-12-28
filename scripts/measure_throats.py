"""Measure the shapes of twelve throats from MRI scans and write src/lnae/models/throats.json.

Needs the zip files of https://zenodo.org/records/4954817 (CC0) in data/vocal_tract/zip, and two packages that LNAE itself
does not use: uv run --with scipy --with pillow scripts/measure_throats.py

The lines below were drawn by hand on the middle slice of each scan (pixels, from the vocal folds to the teeth). The
program centres them in the airway and measures the dark area across them. Singer 13 is left out: the uvula closes the
airway on "a". Teeth and bone are as dark as air in these scans, so the mouth is limited to 48 mm across.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

LINES = {
    "a": """
44,96 47,87 52,76 57,65 59,50 58,40 56,31 50,25 42,20 30,18 18,19 8,24 1,29
48,86 51,80 56,70 60,62 62,50 61,40 57,30 50,22 42,15 30,15 20,18 10,24 1,30
53,67 57,61 62,55 68,50 69,42 67,35 63,27 54,21 45,16 30,15 15,18 1,27
43,79 47,74 54,62 59,52 59,40 59,30 55,22 45,15 30,14 15,17 1,25
50,80 56,73 60,64 63,55 64,40 62,28 58,20 50,12 40,8 28,8 15,14 1,25
47,89 51,83 58,73 64,63 64,50 62,40 60,31 53,25 40,18 25,15 12,20 1,28
58,94 61,84 67,70 71,60 69,48 66,38 62,28 53,22 40,18 25,16 12,20 1,27
48,87 52,80 56,72 60,62 61,50 61,38 59,26 54,19 45,14 30,13 15,19 1,29
51,84 54,76 58,66 61,55 59,42 57,30 52,20 42,14 30,13 18,17 1,26
53,83 58,76 63,64 64,55 63,47 62,40 60,32 54,21 45,14 30,13 15,14 1,22
48,87 52,78 60,66 66,56 66,44 63,33 55,26 45,18 30,14 18,16 8,22 1,29
50,88 55,79 60,70 64,56 63,42 58,32 50,25 43,18 30,14 18,15 8,22 1,29""",
    "o": """
44,93 46,87 50,78 56,70 61,60 62,50 62,40 60,31 55,26 50,25 44,20 32,16 18,16 8,19 1,24
48,79 51,76 56,68 60,60 64,50 64,40 61,28 56,21 50,14 40,9 28,12 18,18 8,24 1,28
50,66 53,62 57,55 62,47 66,38 64,28 59,21 54,15 45,11 30,11 15,15 6,19 1,22
42,82 46,75 52,65 57,54 58,42 58,32 56,24 51,17 42,13 30,13 18,17 8,20 1,22
48,83 52,77 57,68 62,58 64,46 63,34 60,23 56,15 51,9 42,6 28,6 14,10 5,13 1,16
46,88 50,82 55,74 61,66 65,55 66,44 64,34 60,26 54,20 42,15 28,14 14,17 6,21 1,25
57,98 60,91 65,82 71,72 73,60 72,48 69,36 64,27 55,21 42,18 28,16 14,18 6,21 1,24
49,92 52,86 57,76 61,66 63,55 64,42 62,30 57,22 48,17 34,17 20,19 10,23 1,29
54,86 56,80 60,70 64,60 63,46 61,34 57,23 50,15 40,12 28,14 16,19 8,22 1,25
46,86 48,82 52,76 58,66 62,56 60,44 56,33 52,25 48,20 44,17 34,15 20,17 10,20 1,23
48,90 52,84 57,76 63,66 69,55 70,44 67,33 60,26 50,22 38,18 24,16 12,20 5,25 1,28
43,86 47,81 52,73 57,65 62,56 64,46 62,36 57,27 51,20 42,14 30,12 18,15 8,20 1,26""",
    "u": """
43,95 46,89 50,80 57,70 62,60 62,48 62,36 60,27 55,21 49,17 44,13 32,12 18,15 10,22 1,28
47,76 49,73 53,66 59,56 62,46 61,36 58,26 53,17 47,10 36,8 24,10 14,17 7,23 1,27
52,69 55,64 60,57 63,48 63,38 62,28 59,21 55,15 48,10 36,9 22,12 12,18 5,22 1,24
41,83 46,76 52,66 56,55 58,44 59,33 57,23 52,14 44,10 32,10 18,14 8,16 1,17
47,81 51,76 57,68 62,58 64,46 63,34 60,22 56,14 51,9 42,6 28,6 14,9 5,12 1,15
44,92 48,85 53,76 60,66 64,55 65,44 63,33 59,25 53,19 42,14 28,14 14,18 6,22 1,26
58,98 62,88 67,78 72,68 73,56 71,44 68,34 63,26 54,21 42,20 28,16 14,15 6,17 1,20
47,94 51,86 56,76 61,66 63,54 64,42 62,30 57,20 48,16 34,16 20,19 10,23 1,28
53,86 55,79 59,70 62,60 62,48 60,36 58,26 53,16 44,11 34,11 24,15 14,21 7,24 1,26
50,88 52,82 57,73 61,63 62,52 62,42 59,31 55,23 49,16 40,13 28,14 16,17 8,21 1,23
47,90 51,84 56,76 62,66 66,54 66,42 64,32 59,25 54,19 46,13 34,11 20,13 10,17 1,23
43,86 47,80 53,71 59,62 63,52 63,40 61,30 56,23 49,16 40,11 28,11 16,14 8,19 1,25""",
}
POINTS, STEP, SLICE = 41, 0.4, 1.5  # cross-sections per throat; mm between samples; mm between slices


def scan(folder: Path, singer: int, vowel: str) -> tuple[np.ndarray, float]:
    """[slices, rows, columns] and the size of a pixel in mm."""
    from PIL import Image, ImageSequence

    with zipfile.ZipFile(folder / f"MRI subject {singer}.zip") as archive:
        name = next(n for n in archive.namelist() if n.endswith(f"_{vowel}_singing.tif"))
        image = Image.open(io.BytesIO(archive.read(name)))
    volume = np.stack([np.asarray(frame) for frame in ImageSequence.Iterator(image)]).astype("f4")
    return volume / np.quantile(volume, 0.9), 1 / float(image.info["resolution"][0])


def evenly(line: np.ndarray) -> tuple[np.ndarray, float]:
    """POINTS points along the line, and its length."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    at = np.linspace(0, along[-1], POINTS)
    return np.c_[np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])], along[-1]


def measure(volume: np.ndarray, pixel: float, drawn: np.ndarray) -> dict:
    """Length (cm) and cross-sections (cm2) of one airway."""
    import scipy.ndimage as nd

    def asymmetry(c: int) -> float:
        return np.mean([np.abs(volume[c - k, :, :90] - volume[c + k, :, :90]).mean() for k in range(2, 16)])

    middle = min(range(18, len(volume) - 18), key=asymmetry)
    dark = 0.45 * np.quantile(volume[middle - 3 : middle + 4, 20:60, 20:50], 0.5)  # against the tongue
    line, length = evenly(drawn * pixel)
    u, w = np.meshgrid(np.arange(-22, 22.1, STEP), np.arange(-24, 24.1, STEP), indexing="ij")
    for turn in range(4):
        smooth = nd.gaussian_filter1d(line, 2.0, axis=0, mode="nearest")
        ahead = np.gradient(smooth, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        across = np.c_[-ahead[:, 1], ahead[:, 0]]
        areas, centres = [], []
        for point, side in zip(smooth, across):
            x, y = ((point[i] + u * side[i]) / pixel for i in (0, 1))
            plane = nd.map_coordinates(volume, [middle + w / SLICE, y, x], order=1, mode="constant", cval=9)
            parts, _ = nd.label(plane < dark)
            away = np.hypot(u, w * 0.6)
            near = (parts > 0) & (away < 7)
            if not near.any():
                areas.append(0.1)
                centres.append(point)
                continue
            airway = (parts == parts.flat[np.argmin(np.where(near, away, 99))]) & (np.abs(u) < 20)
            airway = nd.binary_opening(airway, iterations=2) | (airway & (np.hypot(u, w) < 4))
            areas.append(max(0.1, airway.sum() * STEP**2 / 100))
            core = airway & (np.abs(w) < 4)
            centres.append(point + np.clip(u[core].mean() if core.any() else 0, -4, 4) * side)
        if turn < 3:
            line, length = evenly(np.array([smooth[0] * 0.5 + line[0] * 0.5, *centres[1:-1], line[-1]]))
    return {"length": float(length / 10), "area": np.array(areas).round(2).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scans", type=Path, default=Path("data/vocal_tract/zip"))
    parser.add_argument("--out", type=Path, default=Path("src/lnae/models/throats.json"))
    args = parser.parse_args()
    vowels = []
    for vowel, lines in LINES.items():
        rows = []
        for singer, line in enumerate(lines.strip().splitlines(), 1):
            drawn = np.array([[float(v) for v in point.split(",")] for point in line.split()])
            rows.append("  " + json.dumps(measure(*scan(args.scans, singer, vowel), drawn)))
        vowels.append(f' "{vowel}": [\n' + ",\n".join(rows) + "\n ]")
    args.out.write_text("{\n" + ",\n".join(vowels) + "\n}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
