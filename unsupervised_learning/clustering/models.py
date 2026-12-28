"""A registry of unsupervised clustering algorithms, without reference labels."""
import numpy as np
from sklearn.cluster import (KMeans, MiniBatchKMeans, AgglomerativeClustering,
    DBSCAN, HDBSCAN, OPTICS, Birch, MeanShift, SpectralClustering, AffinityPropagation)
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture

MODEL_NAMES = ("kmeans", "minibatch_kmeans", "ward", "average_linkage", "complete_linkage",
               "dbscan", "hdbscan", "optics", "birch", "mean_shift", "spectral",
               "gaussian_mixture", "bayesian_gaussian_mixture", "affinity_propagation")


def registry(k=3, seed=44, n_samples=240):
    if not 2 <= k < n_samples:
        raise ValueError("k must be at least two and smaller than the number of rows")
    return {
        "kmeans": KMeans(n_clusters=k, n_init=10, random_state=seed),
        "minibatch_kmeans": MiniBatchKMeans(n_clusters=k, n_init=5, batch_size=64, random_state=seed),
        "ward": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "average_linkage": AgglomerativeClustering(n_clusters=k, linkage="average"),
        "complete_linkage": AgglomerativeClustering(n_clusters=k, linkage="complete"),
        "dbscan": DBSCAN(eps=.30, min_samples=5, n_jobs=1),
        "hdbscan": HDBSCAN(min_cluster_size=12, min_samples=5, n_jobs=1, copy=True),
        "optics": OPTICS(min_samples=5, xi=.05, min_cluster_size=.08, n_jobs=1),
        "birch": Birch(threshold=.35, n_clusters=k),
        "mean_shift": MeanShift(bin_seeding=False, n_jobs=1),
        "spectral": SpectralClustering(n_clusters=k, affinity="rbf", gamma=2,
                                      assign_labels="kmeans", n_init=10, random_state=seed, n_jobs=1),
        "gaussian_mixture": GaussianMixture(n_components=k, covariance_type="full",
                                            reg_covar=1e-5, n_init=3, random_state=seed),
        "bayesian_gaussian_mixture": BayesianGaussianMixture(n_components=k, covariance_type="full",
                                    reg_covar=1e-5, max_iter=500, n_init=2, random_state=seed),
        "affinity_propagation": AffinityPropagation(damping=.8, max_iter=500, random_state=seed),
    }


def fit_labels(model, X):
    # Mix sklearn estimators' fit_predict with an identical output contract.
    labels = np.asarray(model.fit_predict(X))
    if labels.shape != (len(X),) or not np.issubdtype(labels.dtype, np.integer) or (labels < -1).any():
        raise ValueError("Unexpected cluster-label output")
    return labels
