"""Four variables: x, z, w predict y; use color and size for extra dimensions."""
from visualization.common import run, save_png, save_html
import matplotlib.pyplot as plt
import seaborn as sns

FEATURES = ["x", "z", "w", "y"]


def matplotlib_plots(df, out):
    fig = plt.figure(figsize=(11, 5))
    ax = fig.add_subplot(121, projection="3d")
    points = ax.scatter(df.x, df.z, df.w, c=df.y, cmap="viridis", alpha=.8)
    fig.colorbar(points, ax=ax, label="y response", shrink=.7)
    ax.set(xlabel="x", ylabel="z", zlabel="w", title="3D predictors, response as color")
    ax2 = fig.add_subplot(122)
    sizes = 20 + 80 * (df.w - df.w.min()) / max(df.w.max() - df.w.min(), 1e-12)
    points = ax2.scatter(df.x, df.y, c=df.z, s=sizes, cmap="plasma", alpha=.65)
    fig.colorbar(points, ax=ax2, label="z predictor")
    ax2.set(xlabel="x", ylabel="y", title="Color = z; marker area = scaled w")
    fig.tight_layout()
    save_png(fig, out / "matplotlib_four_variable_scatter.png")


def seaborn_plots(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(data=df, x="x", y="y", hue="z", size="w",
                    sizes=(20, 130), palette="viridis", alpha=.65, ax=axes[0])
    axes[0].set_title("Color = z; size = w")
    sns.heatmap(df[FEATURES].corr(), annot=True, vmin=-1, vmax=1,
                cmap="vlag", square=True, ax=axes[1])
    axes[1].set_title("Pearson correlation matrix")
    fig.tight_layout()
    save_png(fig, out / "seaborn_multivariate_scatter_correlation.png")
    g = sns.pairplot(df[FEATURES], diag_kind="hist",
                     plot_kws={"alpha": .55, "s": 15})
    save_png(g.figure, out / "seaborn_scatter_matrix.png")


def plotly_plots(df, out):
    import plotly.express as px
    fig = px.scatter_3d(df, x="x", y="z", z="w", color="y",
                        title="Three predictor axes and response color")
    save_html(fig, out / "plotly_four_variable_3d.html")
    fig = px.scatter_matrix(df, dimensions=FEATURES, title="Four-variable scatter matrix")
    fig.update_traces(diagonal_visible=False)
    save_html(fig, out / "plotly_scatter_matrix.html")


BACKENDS = {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots, "plotly": plotly_plots}
if __name__ == "__main__":
    run("four_variables", BACKENDS)
