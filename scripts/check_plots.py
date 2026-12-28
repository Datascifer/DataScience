"""Decode every generated PNG and ensure Plotly reports carry their own runtime."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
pngs = list(root.rglob("*.png"))
htmls = list(root.rglob("*.html"))
assert pngs or htmls, f"No figures under {root}"
for path in pngs:
    with Image.open(path) as im:
        im.load()
        assert min(im.size) >= 100 and np.asarray(im.convert("L")).std() > 1, path
for path in htmls:
    text = path.read_text(encoding="utf8")
    assert (
        "Plotly.newPlot(" in text
        and "plotly.js v" in text.lower()
        and '<script src="https://cdn.plot.ly' not in text
    ), path
print(f"Checked {len(pngs)} PNGs and {len(htmls)} HTML figures in {root}")
