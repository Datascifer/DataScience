"""Small shared runner; plotting functions remain independently importable."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data.generate_synthetic import DATA_DIR


def save_png(fig, path: Path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_html(fig, path: Path):
    # Embed Plotly.js so the resulting file works offline.
    fig.write_html(str(path), include_plotlyjs=True)


def run(scenario, backends):
    parser = argparse.ArgumentParser(description=f"{scenario}: synthetic data visualizations")
    parser.add_argument("--backend", choices=[*backends, "all"], default="all")
    parser.add_argument("--input", type=Path, default=DATA_DIR / f"{scenario}.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / scenario)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input)
    for name, render in backends.items():
        if args.backend in (name, "all"):
            render(frame, args.output_dir)
