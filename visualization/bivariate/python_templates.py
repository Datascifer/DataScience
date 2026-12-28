"""Two variables per panel: positive, negative, nonlinear and null relationships."""
from visualization.common import run, save_png, save_html
import matplotlib.pyplot as plt
import seaborn as sns

RESPONSES = ["linear_positive", "linear_negative", "nonlinear", "independent"]


def matplotlib_plots(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, response in zip(axes.flat, RESPONSES):
        ax.scatter(df["x"], df[response], alpha=.55, s=18)
        ax.set(xlabel="x", ylabel=response, title=response.replace("_", " ").title())
    fig.tight_layout()
    save_png(fig, out / "matplotlib_scatterplots.png")


def seaborn_plots(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, response in zip(axes.flat, RESPONSES):
        sns.regplot(data=df, x="x", y=response, order=2 if response == "nonlinear" else 1,
                    ci=None, scatter_kws={"alpha": .5, "s": 16}, ax=ax)
    fig.tight_layout()
    save_png(fig, out / "seaborn_regression.png")
    g = sns.jointplot(data=df, x="x", y="linear_positive", kind="hex")
    save_png(g.figure, out / "seaborn_joint_density.png")


def plotly_plots(df, out):
    import plotly.express as px
    long = df.melt(id_vars="x", value_vars=RESPONSES,
                   var_name="relationship", value_name="y")
    fig = px.scatter(long, x="x", y="y", facet_col="relationship", facet_col_wrap=2,
                     opacity=.65, title="Four bivariate relationship scenarios")
    fig.update_yaxes(matches=None)
    save_html(fig, out / "plotly_scatterplots.html")


BACKENDS = {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots, "plotly": plotly_plots}
if __name__ == "__main__":
    run("bivariate", BACKENDS)
