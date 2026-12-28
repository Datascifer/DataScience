"""Rebuild all ten synthetic research labs and their linked evidence."""

import argparse
import hashlib
import json
import platform
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from . import (
    xi_science,
    xii_governance,
    xiii_vision,
    xiv_graphs,
    xix_math,
    xv_generation,
    xvi_world,
    xvii_agents,
    xviii_finance,
    xx_reproduce,
)

LABS = [
    xi_science,
    xii_governance,
    xiii_vision,
    xiv_graphs,
    xv_generation,
    xvi_world,
    xvii_agents,
    xviii_finance,
    xix_math,
    xx_reproduce,
]


def run(seed=42, out="outputs/research"):
    root = Path(out)
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    names = [m.__name__.split(".")[-1].replace("_", " · ").upper() for m in LABS]
    fig, axes = plt.subplots(5, 2, figsize=(12, 19), layout="constrained")
    html = make_subplots(rows=5, cols=2, subplot_titles=names, vertical_spacing=0.075)
    metrics = {}
    profile = {}
    for i, module in enumerate(LABS):
        name = names[i]
        folder = root / module.__name__.split(".")[-1]
        folder.mkdir(exist_ok=True)
        start = time.perf_counter()
        tracemalloc.start()
        try:
            results, (xlabel, ylabel, x, y, color) = module.run(seed, folder)
            profile[name] = {
                "seconds": time.perf_counter() - start,
                "python_peak": tracemalloc.get_traced_memory()[1],
            }
        finally:
            tracemalloc.stop()
        print(name, results, flush=True)
        metrics[name] = {k: float(v) for k, v in results.items()}
        np.savetxt(
            folder / "scatter.csv",
            np.c_[x, y, color],
            delimiter=",",
            header=f"{xlabel},{ylabel},color",
            comments="",
        )
        ax = axes.flat[i]
        ax.scatter(x, y, c=color, cmap="viridis", s=20, alpha=0.8)
        ax.set(title=name, xlabel=xlabel, ylabel=ylabel)
        row, col = i // 2 + 1, i % 2 + 1
        html.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                marker={"color": color, "colorscale": "Viridis"},
                showlegend=False,
            ),
            row,
            col,
        )
        html.update_xaxes(title_text=xlabel, row=row, col=col)
        html.update_yaxes(title_text=ylabel, row=row, col=col)
    fig.savefig(root / "research.png")
    plt.close(fig)
    html.update_layout(height=2000, width=1200)
    html.write_html(root / "research.html")
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    m = metrics[names[-1]]
    (root / "report.md").write_text(f"""# Repeated synthetic regression study

We compared linear and quadratic ridge pipelines across 30 independent draws from a quadratic signal. Each draw used 160 training and 80 test cases. We resampled paired MSE differences 2,000 times.

Mean MSE was {m["linear"]:.4f} for linear features and {m["quadratic"]:.4f} for quadratic features. The mean reduction was {m["delta"]:.4f} with a percentile 95% interval of [{m["low"]:.4f}, {m["high"]:.4f}].

The generator favors the quadratic specification. These results describe this simulation only. See [paired errors](xx_reproduce/paired.csv) and [manifest](manifest.json).
""")
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "profile": profile,
                "sha256": hashes,
            },
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/research")
    p.add_argument("--seed", type=int, default=42)
    run(**vars(p.parse_args()))
