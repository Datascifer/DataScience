"""Deterministic numeric unsupervised-learning fixtures with optional reference labels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_moons, make_circles, make_swiss_roll

DATA_DIR = Path(__file__).resolve().parent / "synthetic" / "phase_iv"
SEED = 44
SCENARIOS = ("spherical", "anisotropic", "moons", "circles", "varying_density",
             "background_noise", "high_dimensional", "nonnegative_counts", "swiss_roll", "null")


def generate(n=240, seed=SEED):
    if n < 120 or n % 12:
        raise ValueError("n must be >= 120 and divisible by 12")
    rng = np.random.default_rng(seed)

    def table(x, labels=None, latent=None):
        x = np.asarray(x)
        frame = pd.DataFrame(x, columns=[f"x{i+1}" for i in range(x.shape[1])])
        frame.insert(0, "row_id", np.arange(len(frame)))
        if labels is not None:
            frame["reference_label"] = labels
        if latent is not None:
            frame["latent_coordinate"] = latent
        return frame

    x, y = make_blobs(n_samples=n, centers=[[-4, -2], [0, 4], [4, -2]],
                      cluster_std=.72, random_state=seed)
    spherical = table(x, y)
    anisotropic = table(x @ np.array([[.65, 1.1], [-.4, .35]]), y)
    x, y = make_moons(n_samples=n, noise=.065, random_state=seed)
    moons = table(x, y)
    x, y = make_circles(n_samples=n, noise=.045, factor=.45, random_state=seed)
    circles = table(x, y)
    x, y = make_blobs(n_samples=n, centers=[[-4, -1], [0, 3], [4, -1]],
                      cluster_std=[.22, .72, 1.35], random_state=seed)
    density = table(x, y)
    count_noise = n // 6
    x, y = make_blobs(n_samples=n-count_noise, centers=[[-4, -2], [0, 4], [4, -2]],
                      cluster_std=.55, random_state=seed)
    x = np.vstack([x, rng.uniform(-7, 7, (count_noise, 2))])
    y = np.concatenate([y, np.full(count_noise, -1, dtype=int)])
    order = rng.permutation(n)
    noise = table(x[order], y[order])
    centers = np.array([[-3, -3, 0, 0], [3, 0, 3, -3], [0, 3, -3, 3]])
    signal, y = make_blobs(n_samples=n, centers=centers, cluster_std=.75, random_state=seed)
    # Redundant combinations and independent distractors; metadata never enters models.
    high = table(np.column_stack([signal, signal @ rng.normal(size=(4, 4)) +
                                  rng.normal(0, .2, (n, 4)), rng.normal(0, 1, (n, 8))]), y)
    # Nonnegative event counts with three dominant latent profiles; NMF-compatible.
    profiles = np.full((3, 12), .5)
    for k in range(3):
        profiles[k, 4*k:4*(k+1)] = 6
    y = np.arange(n) % 3
    rng.shuffle(y)
    counts = table(rng.poisson(profiles[y]), y)
    x, latent = make_swiss_roll(n_samples=n, noise=.08, random_state=seed)
    roll = table(x, latent=latent)
    null = table(rng.normal(size=(n, 2)))
    return dict(zip(SCENARIOS, [spherical, anisotropic, moons, circles, density, noise,
                               high, counts, roll, null]))


def write_datasets(output_dir=DATA_DIR, n=240, seed=SEED):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = generate(n, seed)
    for name, frame in frames.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")
    return frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output-dir", type=Path, default=DATA_DIR)
    a = p.parse_args()
    print(f"Wrote {len(write_datasets(a.output_dir, a.n, a.seed))} synthetic datasets")
