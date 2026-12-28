"""Partition scores with an explicit noise convention and undefined-score handling."""
import numpy as np
from sklearn.metrics import (silhouette_score, calinski_harabasz_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score,
                             adjusted_mutual_info_score, v_measure_score)


def scores(X, labels, truth=None):
    labels = np.asarray(labels)
    if labels.shape != (len(X),):
        raise ValueError("Label count mismatch")
    kept = labels >= 0
    k = len(np.unique(labels[kept]))
    n = int(kept.sum())
    result = dict(n_clusters=k, assigned_rows=n, noise_rows=len(X)-n,
                  coverage=n/len(X), silhouette=np.nan, calinski_harabasz=np.nan,
                  davies_bouldin=np.nan, ari_all=np.nan, nmi_all=np.nan, ami_all=np.nan,
                  v_measure_all=np.nan, ari_reference_inliers=np.nan,
                  reference_noise_recall=np.nan, reference_inlier_coverage=np.nan)
    if 2 <= k < n:
        # Exact Euclidean scores on assigned data, not on the plotting projection.
        result.update(silhouette=silhouette_score(X[kept], labels[kept]),
                      calinski_harabasz=calinski_harabasz_score(X[kept], labels[kept]),
                      davies_bouldin=davies_bouldin_score(X[kept], labels[kept]))
    if truth is not None:
        truth = np.asarray(truth)
        if truth.shape != labels.shape:
            raise ValueError("Reference count mismatch")
        # Noise is one label for all-row agreement; do not equate it to a discovered cluster.
        result.update(ari_all=adjusted_rand_score(truth, labels),
                      nmi_all=normalized_mutual_info_score(truth, labels),
                      ami_all=adjusted_mutual_info_score(truth, labels),
                      v_measure_all=v_measure_score(truth, labels))
        known = truth >= 0
        if known.sum() >= 2:
            # Keep predicted noise for known inliers: dropping it would reward abstention.
            result["ari_reference_inliers"] = adjusted_rand_score(truth[known], labels[known])
            result["reference_inlier_coverage"] = float(kept[known].mean())
        if (~known).any():
            result["reference_noise_recall"] = float((~kept[~known]).mean())
    return result
