"""Four-feature unsupervised clustering, PCA visualization and validation."""
import argparse
from pathlib import Path
from visualization.common import save_png, save_html
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from data.generate_synthetic import DATA_DIR

FEATURES = ["x", "z", "w", "v"]


def fit_clusters(df):
    """Fit on standardized features only; ground truth is evaluation-only."""
    X = StandardScaler().fit_transform(df[FEATURES])
    pca = PCA(n_components=2)
    scores = pca.fit_transform(X)
    projection = pd.DataFrame(scores, columns=["PC1", "PC2"], index=df.index)
    models = {
        "kmeans": KMeans(n_clusters=3, random_state=42, n_init=20),
        "dbscan": DBSCAN(eps=.65, min_samples=5),
        "agglomerative": AgglomerativeClustering(n_clusters=3),
    }
    metrics = []
    for name, model in models.items():
        labels = model.fit_predict(X)
        projection[name] = labels
        # DBSCAN's -1 means noise. Evaluate silhouette on non-noise points.
        keep = labels != -1
        k = len(np.unique(labels[keep]))
        silhouette = (
            silhouette_score(X[keep], labels[keep])
            if 2 <= k < keep.sum() else np.nan
        )
        metrics.append({
            "algorithm": name, "clusters": k, "noise_points": int((~keep).sum()),
            "silhouette_non_noise": silhouette,
            "adjusted_rand_index_including_noise": (
                adjusted_rand_score(df.true_cluster, labels)
                if "true_cluster" in df else np.nan
            ),
        })
    if "true_cluster" in df:
        projection["true_cluster"] = df.true_cluster
    return projection, pd.DataFrame(metrics), pca.explained_variance_ratio_


def matplotlib_plots(projection, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, name in zip(axes, ["kmeans", "dbscan", "agglomerative"]):
        for label, group in projection.groupby(name):
            ax.scatter(group.PC1, group.PC2, s=21, alpha=.75,
                       label="Noise" if label == -1 else f"Cluster {label}")
        ax.set(xlabel="PC1", ylabel="PC2", title=name)
        ax.legend(fontsize="small")
    fig.tight_layout()
    save_png(fig, out / "matplotlib_pca_clusters.png")


def seaborn_plots(projection, out):
    long = projection.melt(id_vars=["PC1", "PC2"],
                           value_vars=["kmeans", "dbscan", "agglomerative"],
                           var_name="algorithm", value_name="label")
    long["label"] = long["label"].astype(str).replace({"-1": "noise"})
    g = sns.relplot(data=long, x="PC1", y="PC2", hue="label",
                    col="algorithm", kind="scatter", alpha=.75, height=4)
    save_png(g.figure, out / "seaborn_cluster_comparison.png")


def plotly_plots(projection, out):
    import plotly.express as px
    long = projection.melt(id_vars=["PC1", "PC2"],
                           value_vars=["kmeans", "dbscan", "agglomerative"],
                           var_name="algorithm", value_name="label")
    long["label"] = long["label"].astype(str).replace({"-1": "noise"})
    fig = px.scatter(long, x="PC1", y="PC2", color="label", facet_col="algorithm",
                     title="Clustering in four-dimensional feature space, shown in PCA")
    save_html(fig, out / "plotly_cluster_comparison.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "clusters.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/clustering"))
    parser.add_argument("--backend", choices=["matplotlib", "seaborn", "plotly", "all"], default="all")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    projected, metrics, variance = fit_clusters(pd.read_csv(args.input))
    projected.to_csv(args.output_dir / "cluster_assignments.csv", index=False)
    metrics.to_csv(args.output_dir / "clustering_metrics.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"Two PCA axes explain {variance.sum():.1%} of standardized variance")
    for name, func in {"matplotlib": matplotlib_plots, "seaborn": seaborn_plots,
                       "plotly": plotly_plots}.items():
        if args.backend in (name, "all"):
            func(projected, args.output_dir)
