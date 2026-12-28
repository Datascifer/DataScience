"""Q-Q and P-P diagnostics; compare fitted likelihoods on the same observations."""
from visualization.common import save_png
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from probability.common import scenario_args, load_frame


def qq_pp(observations, law):
    x = np.sort(np.asarray(observations, dtype=float))
    # Mid-rank plotting positions avoid 0 and 1, where some quantiles diverge.
    p = (np.arange(len(x))+.5)/len(x)
    return law.ppf(p), x, p, law.cdf(x)


def compare_positive_sample(x):
    """AIC for fitted laws on identical data; fixed location not counted."""
    x = np.asarray(x, dtype=float)
    if np.any(x <= 0) or not np.isfinite(x).all():
        raise ValueError("Expected strictly positive finite observations")
    models = {
        "normal": (stats.norm, stats.norm.fit(x), 2),
        "lognormal": (stats.lognorm, stats.lognorm.fit(x, floc=0), 2),
        "gamma": (stats.gamma, stats.gamma.fit(x, floc=0), 2),
        "weibull": (stats.weibull_min, stats.weibull_min.fit(x, floc=0), 2),
    }
    rows = []
    for name, (dist, params, k) in models.items():
        log_likelihood = dist.logpdf(x, *params).sum()
        rows.append({"distribution": name, "n_parameters": k, "log_likelihood": log_likelihood,
                     "aic": 2*k-2*log_likelihood, "bic": k*np.log(len(x))-2*log_likelihood})
    results = pd.DataFrame(rows).sort_values("aic")
    results["delta_aic"] = results.aic-results.aic.min()
    return results


def render(df, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, name in enumerate(["normal", "right_skew", "heavy_tail"]):
        sample = df[name].to_numpy()
        law = stats.norm(*stats.norm.fit(sample))
        expected, observed, empirical_p, model_p = qq_pp(sample,law)
        lo, hi = min(expected.min(),observed.min()),max(expected.max(),observed.max())
        axes[0,i].scatter(expected,observed,s=12)
        axes[0,i].plot([lo,hi],[lo,hi],color="black",linestyle="--")
        axes[0,i].set(title=name+" — Q-Q",xlabel="Fitted normal quantile",ylabel="Observed quantile")
        axes[1,i].scatter(model_p,empirical_p,s=12)
        axes[1,i].plot([0,1],[0,1],color="black",linestyle="--")
        axes[1,i].set(title=name+" — P-P",xlabel="Fitted normal CDF",ylabel="Empirical probability")
    fig.tight_layout()
    save_png(fig, out / "qq_pp_normal_diagnostics.png")


if __name__ == "__main__":
    args = scenario_args("diagnostics", "diagnostics", default_backend=None).parse_args()
    df = load_frame(args)
    compare_positive_sample(df.right_skew).to_csv(args.output_dir / "fitted_aic_bic.csv", index=False)
    render(df, args.output_dir)
