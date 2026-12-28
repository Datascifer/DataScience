"""Three variables: x and z predict y; color, 3D axes and an interaction surface."""
from visualization.common import run, save_png, save_html
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def matplotlib_plots(df, out):
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(121)
    points = ax.scatter(df.x, df.y, c=df.z, cmap="viridis", alpha=.8)
    fig.colorbar(points, ax=ax, label="z predictor")
    ax.set(xlabel="x", ylabel="y", title="Third variable encoded as color")
    ax3 = fig.add_subplot(122, projection="3d")
    ax3.scatter(df.x, df.z, df.y, s=12, alpha=.6)
    # Descriptive fitted surface (not held-out predictive performance).
    grid = np.linspace(-3, 3, 35)
    gx, gz = np.meshgrid(grid, grid)
    model = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
    model.fit(df[["x", "z"]].to_numpy(), df.y)
    gy = model.predict(np.column_stack([gx.ravel(), gz.ravel()])).reshape(gx.shape)
    ax3.plot_surface(gx, gz, gy, alpha=.35, cmap="viridis")
    ax3.set(xlabel="x", ylabel="z", zlabel="y", title="Fitted response surface")
    fig.tight_layout()
    save_png(fig, out / "matplotlib_3d_surface.png")


def seaborn_plots(df, out):
    g = sns.pairplot(df[["x", "z", "y"]], diag_kind="hist",
                     plot_kws={"alpha": .55, "s": 18})
    save_png(g.figure, out / "seaborn_pairplot.png")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="x", y="y", hue="z", palette="viridis", ax=ax)
    ax.set_title("Conditional pattern: x and y, colored by z")
    save_png(fig, out / "seaborn_conditioned_scatter.png")


def plotly_plots(df, out):
    import plotly.express as px
    fig = px.scatter_3d(df, x="x", y="z", z="y", color="y",
                        title="Three-variable response space")
    save_html(fig, out / "plotly_3d_scatter.html")


BACKENDS = {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots, "plotly": plotly_plots}
if __name__ == "__main__":
    run("three_variables", BACKENDS)
