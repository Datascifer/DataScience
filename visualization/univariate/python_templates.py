"""One variable at a time: histograms, densities, ECDFs, box plots."""
from visualization.common import run, save_png, save_html
import matplotlib.pyplot as plt
import seaborn as sns


def matplotlib_plots(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, df.columns):
        ax.hist(df[col], bins=24, density=True, color="#3178a8", alpha=.8)
        ax.set(title=col, xlabel="Value", ylabel="Density")
    fig.tight_layout()
    save_png(fig, out / "matplotlib_histograms.png")


def seaborn_plots(df, out):
    long = df.melt(var_name="distribution", value_name="value")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.ecdfplot(data=long, x="value", hue="distribution", ax=axes[0])
    sns.boxplot(data=long, x="distribution", y="value", ax=axes[1])
    axes[0].set_title("Empirical cumulative distributions")
    axes[1].set_title("Median, spread and outliers")
    fig.tight_layout()
    save_png(fig, out / "seaborn_ecdf_boxplot.png")
    g = sns.displot(data=long, x="value", col="distribution", col_wrap=2,
                    kde=True, stat="density", common_norm=False, bins=24,
                    facet_kws={"sharey": False})
    save_png(g.figure, out / "seaborn_histogram_kde.png")


def plotly_plots(df, out):
    import plotly.express as px
    long = df.melt(var_name="distribution", value_name="value")
    fig = px.histogram(long, x="value", facet_col="distribution", facet_col_wrap=2,
                       histnorm="probability density", nbins=24, marginal="rug",
                       title="Synthetic distribution shapes")
    save_html(fig, out / "plotly_distributions.html")


BACKENDS = {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots, "plotly": plotly_plots}
if __name__ == "__main__":
    run("distributions", BACKENDS)
