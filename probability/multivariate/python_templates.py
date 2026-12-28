"""Joint, marginal and conditional Gaussian distributions with known parameters."""
from visualization.common import save_png, save_html
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

from probability.common import scenario_args, load_frame, render_selected

MEAN = np.array([1., 2.])
COV = np.array([[4., 2.4], [2.4, 4.]])


def conditional_y_given_x(x, mean=MEAN, cov=COV):
    """Conditional Gaussian mean and standard deviation; not fitted from data."""
    mean_y = mean[1] + cov[1, 0] / cov[0, 0] * (np.asarray(x) - mean[0])
    variance_y = cov[1, 1] - cov[1, 0]**2 / cov[0, 0]
    return mean_y, np.sqrt(variance_y)


def matplotlib_plots(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.linspace(-6, 8, 100)
    y = np.linspace(-5, 9, 100)
    gx, gy = np.meshgrid(x, y)
    joint_pdf = stats.multivariate_normal(MEAN, COV).pdf(np.dstack((gx, gy)))
    axes[0].contour(gx, gy, joint_pdf, levels=8, cmap="viridis")
    axes[0].scatter(df.x, df.y, alpha=.45, s=13)
    axes[0].set(title="Known joint density", xlabel="x", ylabel="y")
    cond_mean, cond_sd = conditional_y_given_x(x)
    axes[1].scatter(df.x, df.y, alpha=.45, s=13)
    axes[1].plot(x, cond_mean, color="black", label="E[Y | X=x]")
    axes[1].fill_between(x, cond_mean-1.96*cond_sd, cond_mean+1.96*cond_sd,
                         alpha=.2, label="95% conditional outcome interval")
    axes[1].set(title="Conditional distribution", xlabel="x", ylabel="y")
    axes[1].legend()
    fig.tight_layout()
    save_png(fig, out / "matplotlib_joint_conditional.png")


def seaborn_plots(df, out):
    g = sns.jointplot(data=df, x="x", y="y", kind="kde", fill=True)
    save_png(g.figure, out / "seaborn_joint_marginals.png")


def plotly_plots(df, out):
    import plotly.express as px
    fig = px.scatter(df, x="x", y="y", color="z", marginal_x="histogram",
                     marginal_y="histogram", title="Joint observations and marginal distributions")
    save_html(fig, out / "plotly_joint_marginals.html")


if __name__ == "__main__":
    args = scenario_args("multivariate", "joint_gaussian").parse_args()
    df = load_frame(args)
    render_selected(args.backend, {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots,
                                   "plotly": plotly_plots}, df, args.output_dir)
