"""Prospective two-sided independent-sample t-test power (equal allocation)."""
from visualization.common import save_png
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestIndPower
from scipy import integrate, stats
from probability.common import scenario_args


def balanced_power(effect_size, n, alpha=.05):
    """Statsmodels power with stable conditional-normal quadrature fallback.

    Very small tails of the noncentral t CDF can return NaN in some
    SciPy versions. For such cases integrate conditional normal tail
    probabilities over the independent chi-square denominator instead.
    """
    estimate = TTestIndPower().power(effect_size=effect_size, nobs1=n,
                                      alpha=alpha, ratio=1, alternative="two-sided")
    if np.isfinite(estimate) and 0 <= estimate <= 1:
        return float(estimate)
    df = 2*n-2
    critical = stats.t.ppf(1-alpha/2, df)
    noncentrality = effect_size*np.sqrt(n/2)

    def conditional_probability(u):
        cutoff = critical*np.sqrt(stats.chi2.ppf(u, df)/df)
        return stats.norm.sf(cutoff-noncentrality) + stats.norm.cdf(-cutoff-noncentrality)

    return float(np.clip(integrate.quad(conditional_probability, 0, 1,
                                        epsabs=1e-12)[0], 0, 1))


def sample_size(effect_size=.5, alpha=.05, target_power=.8):
    if effect_size <= 0 or not 0 < alpha < 1 or not 0 < target_power < 1:
        raise ValueError("Invalid effect size, alpha or target power")
    model = TTestIndPower()
    continuous = model.solve_power(effect_size=effect_size, alpha=alpha,
                                   power=target_power, ratio=1, alternative="two-sided")
    n = int(np.ceil(continuous))
    achieved = balanced_power(effect_size, n, alpha)
    return n, achieved


def power_curves(effects=(.2,.5,.8), alpha=.05):
    n = np.arange(10, 401, 5)
    return pd.DataFrame([{"effect_size": d, "n_per_group": size,
                          "power": balanced_power(d, size, alpha)}
                         for d in effects for size in n])


def render(curves, out, target=.8):
    fig, ax = plt.subplots(figsize=(8,5))
    for d,group in curves.groupby("effect_size"):
        ax.plot(group.n_per_group,group.power,label=f"Cohen d={d}")
    ax.axhline(target, color="black",linestyle="--",label=f"Target power {target:.0%}")
    ax.set(xlabel="Sample size per group",ylabel="Power",ylim=(0,1.02),
           title="Prospective power, balanced two-sample t-test")
    ax.legend()
    save_png(fig, out / "prospective_power_curves.png")


if __name__ == "__main__":
    parser = scenario_args("power", default_backend=None)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--target", type=float, default=.8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves = power_curves(alpha=args.alpha)
    curves.to_csv(args.output_dir / "power_curves.csv", index=False)
    estimates = []
    for d in [.2,.5,.8]:
        n,achieved = sample_size(d,args.alpha,args.target)
        estimates.append({"effect_size":d,"n_per_group":n,"total_n":2*n,"achieved_power":achieved})
    pd.DataFrame(estimates).to_csv(args.output_dir / "required_sample_sizes.csv",index=False)
    render(curves,args.output_dir,args.target)
