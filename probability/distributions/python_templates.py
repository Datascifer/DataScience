"""Known theoretical probability laws versus reproducible observed samples."""
from visualization.common import save_png, save_html
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from probability.common import scenario_args, load_frame, render_selected


def definitions():
    # (frozen scipy law, discrete?)
    return {
        "normal": (stats.norm(), False),
        "uniform": (stats.uniform(), False),
        "bernoulli": (stats.bernoulli(.35), True),
        "binomial": (stats.binom(10, .35), True),
        "poisson": (stats.poisson(3), True),
        "exponential": (stats.expon(), False),
        "gamma": (stats.gamma(a=2, scale=1.5), False),
        "beta": (stats.beta(a=2, b=5), False),
        "weibull": (stats.weibull_min(c=1.6, scale=2), False),
        "lognormal": (stats.lognorm(s=.55, scale=np.exp(.3)), False),
        "student_t": (stats.t(df=5), False),
    }


def plot_domain(law, discrete):
    if discrete:
        lo, hi = law.ppf([.001, .999]).astype(int)
        return np.arange(lo, hi + 1)
    return np.linspace(*law.ppf([.002, .998]), 300)


def theoretical_summary(df):
    rows = []
    for name, (law, _) in definitions().items():
        rows.append({"distribution": name, "theoretical_mean": law.mean(),
                     "sample_mean": df[name].mean(), "theoretical_variance": law.var(),
                     "sample_variance": df[name].var(ddof=1)})
    return pd.DataFrame(rows)


def matplotlib_plots(df, out):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, (name, (law, discrete)) in zip(axes.flat, definitions().items()):
        x = plot_domain(law, discrete)
        data = df[name].dropna()
        if discrete:
            counts = data.value_counts(normalize=True).sort_index()
            ax.bar(counts.index, counts.values, alpha=.55, label="Empirical mass")
            ax.plot(x, law.pmf(x), "o-", color="black", label="PMF")
            ax.set_ylabel("Probability mass")
        else:
            ax.hist(data, bins=22, density=True, alpha=.55, label="Empirical density")
            ax.plot(x, law.pdf(x), color="black", label="PDF")
            ax.set_ylabel("Density")
        ax.set(title=name.replace("_", " "), xlabel="Value")
        ax.legend(fontsize=7)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    save_png(fig, out / "matplotlib_probability_laws.png")


def seaborn_plots(df, out):
    long = df.melt(var_name="distribution", value_name="value")
    g = sns.displot(long, x="value", col="distribution", col_wrap=3, kind="ecdf",
                    facet_kws={"sharex": False, "sharey": True}, height=2.6)
    g.set_titles("{col_name}")
    save_png(g.figure, out / "seaborn_empirical_cdfs.png")


def plotly_plots(df, out):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=4, cols=3, subplot_titles=list(definitions()))
    for i, (name, (law, discrete)) in enumerate(definitions().items()):
        row, col = i // 3 + 1, i % 3 + 1
        x = plot_domain(law, discrete)
        values = np.sort(df[name].dropna().to_numpy())
        fig.add_trace(go.Scatter(x=values, y=np.arange(1, len(values)+1)/len(values),
                                 mode="lines", line_shape="hv", name="Empirical"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=law.cdf(x), mode="lines",
                                 line_shape="hv" if discrete else "linear",
                                 name="Theoretical"), row=row, col=col)
    fig.update_layout(height=950, title="Empirical and theoretical CDFs", showlegend=False)
    fig.update_yaxes(range=[0, 1], title_text="CDF")
    save_html(fig, out / "plotly_probability_cdfs.html")


def main():
    args = scenario_args("distributions", "distributions").parse_args()
    df = load_frame(args)
    theoretical_summary(df).to_csv(args.output_dir / "theoretical_sample_moments.csv", index=False)
    render_selected(args.backend, {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots,
                                   "plotly": plotly_plots}, df, args.output_dir)


if __name__ == "__main__":
    main()
