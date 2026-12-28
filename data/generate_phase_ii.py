"""Reproducible data for probability, sampling and statistical inference."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "synthetic" / "phase_ii"


def generate(seed=43, n=180):
    """Generate four datasets with distinct analytical purposes."""
    if n < 90 or n % 3:
        raise ValueError("n must be at least 90 and divisible by 3")
    rng = np.random.default_rng(seed)
    distributions = pd.DataFrame({
        "normal": rng.normal(0, 1, n),
        "uniform": rng.uniform(0, 1, n),
        "bernoulli": rng.binomial(1, .35, n),
        "binomial": rng.binomial(10, .35, n),
        "poisson": rng.poisson(3, n),
        "exponential": rng.exponential(1, n),
        "gamma": rng.gamma(2, 1.5, n),
        "beta": rng.beta(2, 5, n),
        "weibull": 2 * rng.weibull(1.6, n),
        "lognormal": rng.lognormal(.3, .55, n),
        "student_t": rng.standard_t(5, n),
    })

    # Correlated Gaussian variables with known generating parameters.
    means = np.array([1., 2.])
    cov = np.array([[4., 2.4], [2.4, 4.]])
    joint = pd.DataFrame(rng.multivariate_normal(means, cov, n), columns=["x", "y"])
    joint["z"] = .5 * joint.x - .4 * joint.y + rng.normal(0, .8, n)

    # Three independent groups and a distinct paired response experiment.
    groups = np.repeat(["A", "B", "C"], n // 3)
    group_means = np.repeat([0., .55, 1.1], n // 3)
    baseline = rng.normal(10, 2, n)
    outcomes = rng.binomial(1, np.repeat([.25, .5, .75], n // 3))
    inference = pd.DataFrame({
        "subject_id": np.arange(1, n + 1),
        "group": groups,
        "measurement": rng.normal(group_means, 1.0, n),
        "before": baseline,
        "after": baseline + rng.normal(.6, .9, n),
        "outcome": np.where(outcomes == 1, "yes", "no"),
    })
    diagnostics = pd.DataFrame({
        "normal": rng.normal(0, 1, n),
        "right_skew": rng.lognormal(.4, .65, n),
        "heavy_tail": rng.standard_t(3, n),
    })
    return {
        "distributions": distributions,
        "joint_gaussian": joint,
        "inference": inference,
        "diagnostics": diagnostics,
    }


def write_datasets(output_dir=DATA_DIR, seed=43, n=180):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = generate(seed, n)
    for name, frame in frames.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False, float_format="%.8f",
                     lineterminator="\n")
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--n", type=int, default=180)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(f"Wrote {len(write_datasets(args.output_dir, args.seed, args.n))} datasets")
