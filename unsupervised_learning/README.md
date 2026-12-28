# Phase IV — Advanced unsupervised learning

A CPU-first teaching library for **clustering and representation learning**.
Models discover structure using numeric predictors only. Synthetic labels and
continuous latent coordinates are used exclusively for post-fit evaluation and
plot colors, never for model fitting or automatic selection.

[Data dictionary](../data/synthetic/phase_iv/README.md) ·
[Architecture / GitDiagram](../docs/architecture.md#phase-iv-advanced-unsupervised-learning) ·
[Complex data generator](../data/generate_complex.py) ·
[SQL shortcuts](../sql/README.md)

## 1. Install and run

From the repository root in a Python environment:

```bash
python -m pip install -r requirements-ml.txt -r requirements-unsupervised.txt
python -m data.generate_phase_iv
python -m unsupervised_learning.clustering.run --scenario moons --k 2
python -m unsupervised_learning.clustering.run --scenario high_dimensional --k 3
python -m unsupervised_learning.clustering.run --scenario background_noise --k 3
python -m unsupervised_learning.dimensionality_reduction.run --scenario nonnegative_counts
python -m unsupervised_learning.dimensionality_reduction.run --scenario swiss_roll
python -m unsupervised_learning.evaluation.stability --scenario varying_density
python -m unsupervised_learning.run_suite
python -m unittest discover -s tests -v
```

Base scikit-learn includes HDBSCAN (since 1.3); this implementation does not
use the separate `hdbscan` Python package. UMAP is provided by `umap-learn`.
Install the Phase III requirements too if you want all earlier Python tests
rather than skips. UMAP's first call may incur Numba compilation overhead.
Use `--no-umap` for the remaining embedding models with the base requirements.
The suite runs every clustering configuration on all ten scenarios and all
applicable embedding methods on three representative scenarios; add
`--all-embeddings` to run every applicable combination (more time and disk).

```bash
python -m unsupervised_learning.clustering.run --scenario circles --k 2 --models dbscan hdbscan optics spectral
python -m unsupervised_learning.clustering.run --scenario null --models kmeans hdbscan
python -m unsupervised_learning.dimensionality_reduction.run --scenario high_dimensional --methods pca ica umap tsne
python -m unsupervised_learning.clustering.run --scenario spherical --input path/to/numeric_data.csv --k 4
```

Inputs must have two or more contiguous numeric feature names `x1, x2, ...`
and at least 30 rows. Optional recognized metadata: unique `row_id`, integer
`reference_label` (−1 = injected/reference noise), finite numeric
`latent_coordinate`. Other columns are rejected, rather than accidentally
included. Missing predictors are median-imputed; all-missing/infinite inputs
are rejected. Fit preprocessing on the dataset being explored. In subsampling
experiments, each subsample independently refits preprocessing. For downstream
predictive modeling, fit preprocessing and a reusable reducer within training
folds instead; this exploratory suite is not a supervised test protocol.

## 2. Clustering catalog (14 configurations)

| Model key | Family | Teaching scenario |
|---|---|---|
| kmeans | Centroid partitioning | spherical |
| minibatch_kmeans | Mini-batch centroid | spherical, larger generated data |
| ward | Agglomerative Ward linkage | compact groups |
| average_linkage | Average-linkage hierarchy | elongated data |
| complete_linkage | Complete-linkage hierarchy | compact groups |
| dbscan | Density-based | moons, noisy data |
| hdbscan | Hierarchical density-based | varying densities |
| optics | Density ordering and Xi extraction | varying densities |
| birch | Clustering feature tree | compact groups |
| mean_shift | Mode seeking | unknown number of compact groups |
| spectral | RBF affinity graph | nonlinear boundaries |
| gaussian_mixture | Gaussian mixture / soft assignments | overlapping ellipses |
| bayesian_gaussian_mixture | Variational Bayesian mixture | mixture structure |
| affinity_propagation | Exemplar-based | unknown number of groups |

Requested `--k` applies only to models that require a cluster/component count;
default 3 is an explicit illustrative choice, not inferred from reference labels.
For Bayesian mixtures it is an upper component limit. Other algorithms infer
their own effective groups or may mark noise. These parameter defaults are
starting points, not guaranteed optimal for each data distribution. All methods
fit the same standardized feature matrix; the PCA projection used for plotting
is not the feature matrix being clustered. Mixture posterior component
probabilities are model-specific soft memberships, not calibrated probabilities
of an external class. The metrics CSV preserves fit warnings and mixture
convergence status rather than hiding convergence problems.

### Metrics and interpretation

- Number of clusters excludes predicted noise label -1; coverage is the fraction
  assigned to non-noise clusters.
- Silhouette (higher), Calinski-Harabasz (higher), Davies-Bouldin (lower) are
  evaluated in standardized feature space only on the assigned observations.
  They are undefined for fewer than two groups or every observation in its own
  cluster. Compare coverage alongside them: excluding hard points can improve
  scores artificially. These Euclidean criteria may favor compact rather than
  curved clusters.
- ARI, NMI, AMI and V-measure are external partition agreement measures, available
  only on labeled synthetic fixtures. Cluster IDs are nominal. All-row scores
  treat -1 as a nominal comparison label; they do not count noise as a discovered
  group. Inlier ARI excludes reference noise but retains predicted noise for true
  inliers; noise recall and reference-inlier coverage are separate diagnostics.
- Do not compare or optimize synthetic truth scores in production where truth is
  absent. A single normal cloud is a negative control: forced partitioners still
  return clusters, and internal scores alone do not prove meaningful structure.
- AIC/BIC are meaningful for Gaussian mixtures fitted to the **same data and
  likelihood**; do not compare them with arbitrary clustering scores.

## 3. Dimensionality reduction (11 methods)

| Key | Method | Notes |
|---|---|---|
| pca | Principal components | centered orthogonal linear projection |
| truncated_svd | Truncated SVD | standardized dense example; sparse uncentered use needs suitable preprocessing |
| ica | FastICA | independent components, sensitive to assumptions and convergence |
| nmf | Nonnegative matrix factorization | raw nonnegative input only; no silent shifting |
| kernel_pca | RBF Kernel PCA | nonlinear projection |
| tsne | t-SNE | local-neighborhood visualization, only fit-transform here |
| umap | UMAP | seeded manifold embedding |
| isomap | Isomap | graph geodesic approximation |
| lle | Locally Linear Embedding | local reconstruction |
| mds | Metric MDS | pairwise-distance geometry |
| random_projection | Gaussian random projection | randomized linear baseline |

All output embeddings are two-dimensional. The default runs all applicable
methods (NMF is included only when the features are nonnegative). The metrics
compare each embedding against the **same standardized feature matrix**:
trustworthiness, exact k-nearest-neighbor overlap, and Spearman correlation of
pairwise distances. NMF fits the unscaled/imputed nonnegative inputs and is
explicitly labeled, so its metric scores describe how the raw-count fit
preserves standardized-space geometry, not just reconstruction quality.
PCA/SVD variance ratios, NMF reconstruction error, t-SNE KL divergence, and
MDS stress are recorded where applicable. Those algorithm-specific objectives
have different definitions and are not comparable across methods.
A standardized-space 15-nearest-neighbor connectivity diagnostic flags
disconnected graphs for Isomap, LLE and UMAP, and the metrics report the number
of distinct embedding coordinates after rounding to six decimal places. This
is a separate diagnostic (not the exact graph of every library); disconnected
graphs can lead to collapsed groups or artificial graph connections.
PCA/SVD/ICA/NMF component weights are saved; signs/scales of representations can
differ and are not causal feature importance.

Avoid interpreting t-SNE or UMAP axis units, cluster area, or long-range gaps
as evidence of real populations; compare several seeds and settings. Neither
an embedding nor a downstream clustering establishes causality. Nonlinear
visualizations are not a replacement for high-dimensional-space evaluation.

## 4. Stability and sensitivity

The stability workflow repeats 80% subsampling, independently fits scalers and
clusterers on each sample, then compares predicted partitions on intersecting
row IDs. It exports pairwise ARI including noise, jointly assigned coverage,
and ARI restricted to jointly assigned observations when both partitions have
at least two groups. A degenerate agreement (e.g. all noise in both samples)
may have perfect all-row ARI and undefined assigned-only ARI; look at all
metrics together. Repeats are not independent statistical trials, and means
are descriptive, not confidence intervals.

Sensitivity sweeps vary k-means cluster count (inertia/elbow), DBSCAN epsilon,
HDBSCAN minimum cluster size, OPTICS Xi, and GMM component count (AIC/BIC).
No algorithm or configuration is automatically declared the winner. Compare
cluster count, coverage, silhouette and stability alongside domain meaning.

## 5. Outputs

Local, ignored output folders under `outputs/phase_iv/`:

- Clustering: assignments, original-unit cluster means, metrics with warnings,
  mixture confidence, Matplotlib small multiples, Seaborn metric heatmap,
  truncated Ward dendrogram, offline interactive Plotly 2D and (when possible)
  3D scatter with a method selector. Gray points are predicted noise (-1).
- Embeddings: numeric embeddings, component weights, metrics, static small
  multiples and metric heatmap, independent-axis interactive Plotly panels.
- Stability: repeated-overlap CSV, aggregate summary, sensitivity CSV, static
  sweep/coverage and stability plots, elbow and GMM AIC/BIC diagnostics.

The default n=240 is intentionally small. Pairwise-distance, neighbor-graph,
MDS, hierarchical and affinity-propagation methods can need quadratic memory
or substantial computational time. Do not interpret these fixtures as large
scale performance benchmarks. Generated binary plots and HTML are not
committed; run the templates to create them locally.

## 6. R counterparts

```r
install.packages(c("ggplot2", "cluster", "dbscan", "mclust", "kernlab",
                   "Rtsne", "uwot", "fastICA", "NMF"))
```

```bash
Rscript unsupervised_learning/r_templates.R moons 2
Rscript unsupervised_learning/r_templates.R nonnegative_counts 3
```

Base R and ggplot2 cover k-means, hierarchical linkages, PCA/SVD and MDS.
Optional packages provide DBSCAN/HDBSCAN/OPTICS, mixtures, spectral clustering,
t-SNE, UMAP, ICA and NMF. R HDBSCAN and OPTICS extraction parameters are
library-specific and not exact parity with Python. Other Python-only models
are not replicated in R. R was unavailable in the current execution workspace;
run these scripts in an R-capable environment before relying on them.

## 7. Documentation and fact-check references

- [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html)
- [scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
- [Adjusted Rand score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)
- [Trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html)
- [t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [NMF](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html)
- [UMAP reproducibility](https://umap-learn.readthedocs.io/en/latest/reproducibility.html)
- [Silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [SQLite window functions](https://www.sqlite.org/windowfunctions.html)

The API behavior was verified in the installed Python environment; documentation
may describe newer versions. Actual test results are recorded in the PR.
