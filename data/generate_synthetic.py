"""Create deterministic, entirely artificial CSV datasets.

Run from the repository root: python -m data.generate_synthetic
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "synthetic"
SEED = 42


def generate(seed: int = SEED, n: int = 240) -> dict[str, pd.DataFrame]:
    """Return six datasets; use n >= 60 for useful example plots."""
    if n < 60:
        raise ValueError("n must be at least 60")
    rng = np.random.default_rng(seed)
    distributions = pd.DataFrame({
        "normal": rng.normal(0, 1, n),
        "uniform": rng.uniform(-2, 2, n),
        "exponential": rng.exponential(1, n),
        "bimodal": rng.normal(rng.choice([-2.0, 2.0], n), 0.55),
    })
    x = rng.uniform(-4, 4, n)
    bivariate = pd.DataFrame({
        "x": x,
        "linear_positive": 1.8 * x + rng.normal(0, 1, n),
        "linear_negative": -1.5 * x + rng.normal(0, 1, n),
        "nonlinear": 0.7 * x**2 + rng.normal(0, 0.8, n),
        "independent": rng.normal(0, 2, n),
    })
    x, z = rng.uniform(-3, 3, (2, n))
    three = pd.DataFrame({
        "x": x, "z": z,
        "y": 2 * x - z + 0.7 * x * z + rng.normal(0, 0.65, n),
    })
    x, z, w = rng.uniform(-3, 3, (3, n))
    four = pd.DataFrame({
        "x": x, "z": z, "w": w,
        "y": 1.5 * x - z + 0.8 * w + 0.6 * x * z + rng.normal(0, 0.65, n),
    })

    # These labels are known synthetic ground truth, never clustering features.
    labels = np.arange(n) % 3
    centers = np.array([[-4, -3, 0, 2], [3, 3, -3, 0], [0, -2, 4, -3]])
    values = centers[labels] + rng.normal(0, 0.65, (n, 4))
    clusters = pd.DataFrame(values, columns=["x", "z", "w", "v"])
    clusters["true_cluster"] = labels
    clusters = clusters.iloc[rng.permutation(n)].reset_index(drop=True)

    prep = pd.DataFrame({
        "observation_id": np.arange(1, n + 1),
        "segment": rng.choice(["A", "B", "C"], n),
        "value": rng.normal(50, 10, n),
        "quantity": rng.integers(1, 12, n),
    })
    prep.loc[rng.choice(n, n // 10, replace=False), "value"] = np.nan
    return {
        "distributions": distributions, "bivariate": bivariate,
        "three_variables": three, "four_variables": four,
        "clusters": clusters, "preparation": prep,
    }


def write_datasets(output_dir: Path = DATA_DIR, seed: int = SEED, n: int = 240):
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = generate(seed, n)
    for name, frame in frames.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n", type=int, default=240)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    frames = write_datasets(args.output_dir, args.seed, args.n)
    print(f"Wrote {len(frames)} synthetic datasets to {args.output_dir}")
