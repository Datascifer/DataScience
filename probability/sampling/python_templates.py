"""Central limit theorem, Monte Carlo estimation and percentile bootstrap."""
from visualization.common import save_png
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from probability.common import scenario_args, load_frame


def simulate_clt(seed=43, repetitions=3000, sample_sizes=(1, 5, 30, 100)):
    """Standardized means from Exp(1), with known population mean and variance."""
    rng = np.random.default_rng(seed)
    return {n: (rng.exponential(1, (repetitions, n)).mean(axis=1)-1)*np.sqrt(n)
            for n in sample_sizes}


def bootstrap_mean(observations, repetitions=4000, seed=43, confidence=.95):
    x = np.asarray(observations, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) < 2:
        raise ValueError("Expected at least two finite observations")
    if repetitions < 2 or not 0 < confidence < 1:
        raise ValueError("Invalid repetition count or confidence")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(repetitions, len(x)), replace=True).mean(axis=1)
    alpha = 1-confidence
    return means, np.quantile(means, [alpha/2, 1-alpha/2])


def estimate_pi(n=15000, seed=43):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1, 1, (n, 2))
    inside = (points**2).sum(axis=1) <= 1
    p = inside.mean()
    return points, inside, 4*p, 4*np.sqrt(p*(1-p)/n)


def render(clt, means, interval, points, inside, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    grid = np.linspace(-4, 5, 300)
    for ax, (n, draws) in zip(axes.flat, clt.items()):
        sns.histplot(draws, bins=35, stat="density", ax=ax)
        ax.plot(grid, stats.norm.pdf(grid), color="black", label="N(0, 1)")
        ax.set(title=f"Sample size = {n}", xlabel="Standardized sample mean")
        ax.legend()
    fig.tight_layout()
    save_png(fig, out / "clt_standardized_means.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sns.histplot(means, bins=35, ax=axes[0])
    for endpoint in interval:
        axes[0].axvline(endpoint, color="darkred", linestyle="--")
    axes[0].set_title("Bootstrap percentile interval for the mean")
    axes[1].scatter(points[:, 0], points[:, 1], c=inside, s=3, alpha=.45)
    axes[1].set(aspect="equal", title="Monte Carlo circle estimation", xlabel="x", ylabel="y")
    fig.tight_layout()
    save_png(fig, out / "bootstrap_and_monte_carlo.png")


if __name__ == "__main__":
    parser = scenario_args("sampling", "distributions", default_backend=None)
    args = parser.parse_args()
    df = load_frame(args)
    clt = simulate_clt()
    means, interval = bootstrap_mean(df.exponential.to_numpy())
    points, inside, pi, se = estimate_pi()
    pd.DataFrame([{"estimate": "sample_mean_bootstrap", "point": df.exponential.mean(),
                   "lower": interval[0], "upper": interval[1]},
                  {"estimate": "monte_carlo_pi", "point": pi,
                   "lower": pi-1.96*se, "upper": pi+1.96*se}]).to_csv(
                       args.output_dir / "sampling_estimates.csv", index=False)
    render(clt, means, interval, points, inside, args.output_dir)
