"""Hypothesis tests, confidence intervals, effect sizes and multiplicity.

The input fixture represents independent subjects and a separate paired
before/after experiment. Adapt the design, not just column names, to real data.
"""
from itertools import combinations

from visualization.common import save_png
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from probability.common import scenario_args, load_frame


def mean_ci(x, confidence=.95):
    """Student t interval for an independent sample mean."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ValueError("Expected a finite sample, n >= 2 and valid confidence")
    half_width = stats.t.ppf((1+confidence)/2, len(x)-1)*stats.sem(x)
    return x.mean()-half_width, x.mean()+half_width


def _groups(a, b):
    groups = tuple(np.asarray(x, dtype=float) for x in (a,b))
    if any(x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() for x in groups):
        raise ValueError("Two finite vectors of at least two observations required")
    if all(np.ptp(x) == 0 for x in groups):
        raise ValueError("Both samples have zero variance")
    return groups


def welch_ci(a, b, confidence=.95):
    """Welch-Satterthwaite interval for the difference in independent means."""
    if not 0 < confidence < 1: raise ValueError("Invalid confidence")
    a, b = _groups(a, b)
    diff = a.mean()-b.mean()
    va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    half = stats.t.ppf((1+confidence)/2, df)*np.sqrt(va+vb)
    return diff-half, diff+half


def hedges_g(a, b):
    """Approximate small-sample correction to pooled standardized difference."""
    a,b = _groups(a,b)
    df = len(a)+len(b)-2
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/df)
    return (1-3/(4*df-1))*(a.mean()-b.mean())/pooled


def analyze(df):
    """Report test statistics and p-values separately from estimands."""
    groups = {name: g.measurement.to_numpy() for name, g in df.groupby("group")}
    a, b, c = (groups[k] for k in ("A", "B", "C"))
    diff = df.after.to_numpy()-df.before.to_numpy()
    samples = [a,b,c]
    grand = np.concatenate(samples)
    between = sum(len(x)*(x.mean()-grand.mean())**2 for x in samples)
    total = ((grand-grand.mean())**2).sum()
    counts = pd.crosstab(df.group, df.outcome)
    chi = stats.chi2_contingency(counts, correction=False)
    mw = stats.mannwhitneyu(a,b,alternative="two-sided")
    kw = stats.kruskal(*samples)
    rows = []
    def add(name, result, metric, value, low=np.nan, high=np.nan, estimand=""):
        rows.append({"test": name, "statistic": result.statistic, "p_value": result.pvalue,
                     "effect_metric": metric, "effect": value,
                     "ci_lower": low, "ci_upper": high, "ci_estimand": estimand})
    add("one_sample_t_A_vs_0", stats.ttest_1samp(a, 0), "mean_difference", a.mean(),
        *mean_ci(a), "mean A minus 0")
    add("welch_t_A_minus_B", stats.ttest_ind(a,b,equal_var=False), "hedges_g", hedges_g(a,b),
        *welch_ci(a,b), "raw mean A minus B")
    add("paired_t_after_minus_before", stats.ttest_rel(df.after, df.before), "cohen_dz",
        diff.mean()/diff.std(ddof=1), *mean_ci(diff), "raw paired mean change")
    add("one_way_anova", stats.f_oneway(*samples), "eta_squared", between/total)
    add("mann_whitney_A_vs_B", mw, "rank_biserial", 2*mw.statistic/(len(a)*len(b))-1)
    add("kruskal_wallis", kw, "eta_squared_H",
        max(0, (kw.statistic-len(samples)+1)/(len(grand)-len(samples))))
    add("chi_square_independence", chi, "cramers_v",
        np.sqrt(chi.statistic/(counts.to_numpy().sum()*(min(counts.shape)-1))))
    results = pd.DataFrame(rows)

    pairwise = []
    for (name_a, a), (name_b, b) in combinations(groups.items(),2):
        result = stats.ttest_ind(a,b,equal_var=False)
        pairwise.append({"comparison": f"{name_a} - {name_b}", "difference": a.mean()-b.mean(),
                         "p_value": result.pvalue, "hedges_g": hedges_g(a,b)})
    pairwise = pd.DataFrame(pairwise)
    pairwise["p_holm"] = multipletests(pairwise.p_value, method="holm")[1]
    assumptions = pd.DataFrame([
        {"check": "Levene median-centered equal variances", "value": stats.levene(*samples, center="median").pvalue},
        {"check": "minimum chi-square expected cell count", "value": chi.expected_freq.min()},
        *[{"check": f"Shapiro normality p-value group {name}", "value": stats.shapiro(x).pvalue}
          for name,x in groups.items()],
        {"check": "Shapiro normality p-value paired differences", "value": stats.shapiro(diff).pvalue},
    ])
    return results, pairwise, assumptions


def render(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sns.boxplot(data=df, x="group", y="measurement", order=sorted(df.group.unique()), ax=axes[0])
    for i, (_, group) in enumerate(df.groupby("group")):
        x = group.measurement.to_numpy()
        lo,hi = mean_ci(x)
        axes[0].errorbar(i,x.mean(), yerr=[[x.mean()-lo],[hi-x.mean()]], fmt="o",
                         color="darkred", capsize=4)
    axes[0].set_title("Independent groups: boxplots and mean 95% CIs")
    diff = df.after-df.before
    sns.histplot(diff, bins=22, kde=True, ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_title("Paired changes: after minus before")
    fig.tight_layout()
    save_png(fig, out / "inference_group_paired.png")


if __name__ == "__main__":
    args = scenario_args("inference", "inference", default_backend=None).parse_args()
    df = load_frame(args)
    results, adjusted, assumptions = analyze(df)
    results.to_csv(args.output_dir / "hypothesis_tests.csv", index=False)
    adjusted.to_csv(args.output_dir / "pairwise_welch_holm.csv", index=False)
    assumptions.to_csv(args.output_dir / "diagnostic_checks.csv", index=False)
    render(df, args.output_dir)
    print(results.to_string(index=False))
