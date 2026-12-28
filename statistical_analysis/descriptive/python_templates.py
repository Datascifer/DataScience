"""Sample moments, units-aware covariance and unitless correlation."""
from visualization.common import save_png
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
from probability.common import scenario_args, load_frame


def descriptive_summary(df):
    numeric = df.select_dtypes("number")
    return pd.DataFrame({
        "n": numeric.count(),
        "missing": numeric.isna().sum(),
        "mean": numeric.mean(),
        "median": numeric.median(),
        "sample_variance": numeric.var(ddof=1),
        "sample_sd": numeric.std(ddof=1),
        "q25": numeric.quantile(.25),
        "q75": numeric.quantile(.75),
        "skewness": numeric.apply(lambda s: stats.skew(s.dropna(), bias=False)),
        "excess_kurtosis": numeric.apply(lambda s: stats.kurtosis(s.dropna(), fisher=True, bias=False)),
    }).rename_axis("variable")


def render(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(df.cov(), annot=True, fmt=".2f", center=0, cmap="vlag", ax=axes[0])
    axes[0].set_title("Sample covariance (units squared or mixed)")
    sns.heatmap(df.corr(), annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=axes[1])
    axes[1].set_title("Pearson correlation (unitless)")
    fig.tight_layout()
    save_png(fig, out / "covariance_correlation.png")


if __name__ == "__main__":
    args = scenario_args("descriptive", "joint_gaussian", default_backend=None).parse_args()
    df = load_frame(args).select_dtypes("number")
    descriptive_summary(df).to_csv(args.output_dir / "descriptive_summary.csv")
    df.cov().to_csv(args.output_dir / "covariance.csv")
    df.corr().to_csv(args.output_dir / "pearson_correlation.csv")
    df.corr(method="spearman").to_csv(args.output_dir / "spearman_correlation.csv")
    render(df, args.output_dir)
