"""Repeated subsampling and parameter sensitivity without reference labels."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from unsupervised_learning.common import features, load_data, prepare, SCENARIOS
from unsupervised_learning.clustering.models import registry, fit_labels
from unsupervised_learning.evaluation.metrics import scores
from unsupervised_learning.visualization.plots import sensitivity_plot


def stability(X, models, k=3, repeats=5, fraction=.8, seed=44):
    if repeats < 2 or not .5 <= fraction < 1:
        raise ValueError("Need >=2 repeats and fraction in [.5, 1)")
    size = int(len(X)*fraction)
    if size <= max(k, 12):
        raise ValueError("Subsample too small")
    rng = np.random.default_rng(seed)
    subsets = [np.sort(rng.choice(len(X), size, replace=False)) for _ in range(repeats)]
    rows = []
    for name in models:
        fits = []
        for i, idx in enumerate(subsets):
            a = prepare(X.iloc[idx])  # Refit preprocessing within every subsample.
            model = registry(k, seed+i, len(idx))[name]
            fits.append(pd.Series(fit_labels(model, a), index=idx))
        for (i, a), (j, b) in combinations(enumerate(fits), 2):
            common = a.index.intersection(b.index)
            aa, bb = a.loc[common].to_numpy(), b.loc[common].to_numpy()
            assigned = (aa >= 0) & (bb >= 0)
            # Degenerate agreements (e.g. both all noise) must not indicate stable clusters.
            valid = len(np.unique(aa[assigned])) >= 2 and len(np.unique(bb[assigned])) >= 2
            rows.append(dict(model=name, repeat_a=i, repeat_b=j, overlap=len(common),
                ari_all=adjusted_rand_score(aa, bb),
                joint_coverage=float(assigned.mean()),
                ari_joint_assigned=adjusted_rand_score(aa[assigned], bb[assigned]) if valid else np.nan))
    return pd.DataFrame(rows)


def sensitivity(X, seed=44):
    a = prepare(X)
    rows = []
    grids = [("kmeans", "n_clusters", [2,3,4,5,6]),
             ("dbscan", "eps", [.12,.2,.3,.45,.65]),
             ("hdbscan", "min_cluster_size", [6,10,16,25,40]),
             ("optics", "xi", [.025,.05,.10,.15,.2]),
             ("gaussian_mixture", "n_components", [2,3,4,5,6])]
    for name, parameter, values in grids:
        for value in values:
            model = registry(3, seed, len(a))[name].set_params(**{parameter:value})
            labels = fit_labels(model, a)
            row = scores(a, labels)
            rows.append(dict(model=name, parameter=parameter, value=value,
                             **{key:row[key] for key in ("n_clusters","coverage","silhouette",
                                                          "calinski_harabasz","davies_bouldin")},
                             inertia=float(model.inertia_) if name=="kmeans" else np.nan,
                             gmm_aic=float(model.aic(a)) if name=="gaussian_mixture" else np.nan,
                             gmm_bic=float(model.bic(a)) if name=="gaussian_mixture" else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=SCENARIOS, default="varying_density")
    p.add_argument("--input", type=Path)
    p.add_argument("--models", nargs="+", default=["kmeans","hdbscan","dbscan","gaussian_mixture"],
                   choices=list(registry()))
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/phase_iv/stability"))
    args = p.parse_args()
    out = args.output_dir / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    X = features(load_data(args.scenario, args.input))
    with threadpool_limits(limits=1):
        pairs = stability(X, args.models, args.k, args.repeats)
        pairs.to_csv(out/"stability_pairs.csv", index=False)
        summary = pairs.groupby("model").agg(
            mean_ari_all=("ari_all","mean"), mean_joint_coverage=("joint_coverage","mean"),
            mean_ari_joint_assigned=("ari_joint_assigned","mean"), valid_pairs=("ari_joint_assigned","count"),
            pairs=("ari_all","size")).reset_index()
        summary.to_csv(out/"stability_summary.csv", index=False)
        sweep = sensitivity(X)
        sweep.to_csv(out/"sensitivity.csv", index=False)
        sensitivity_plot(sweep, summary, out)
    print(summary.to_string(index=False))
