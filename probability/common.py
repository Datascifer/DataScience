"""Shared Phase II path handling; use Python modules from repository root."""
import argparse
from pathlib import Path
import pandas as pd

from data.generate_phase_ii import DATA_DIR


def scenario_args(name, default_dataset=None, default_backend="all"):
    parser = argparse.ArgumentParser(description=name.replace("_", " ").title())
    if default_dataset:
        parser.add_argument("--input", type=Path, default=DATA_DIR / f"{default_dataset}.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase_ii") / name)
    if default_backend is not None:
        parser.add_argument("--backend", choices=["matplotlib", "seaborn", "plotly", "all"],
                            default=default_backend)
    return parser


def load_frame(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return pd.read_csv(args.input)


def render_selected(backend, renderers, *args):
    for name, renderer in renderers.items():
        if backend in (name, "all"):
            renderer(*args)
