# DataScience v1.4.0 | Reproduction and visualization guide

[Managed sign-in and staging validation](../dashboards/private/DEPLOYMENT.md)

[Private dashboard and deployment guide](../dashboards/private/README.md)

[Dashboard and data application guide](../dashboards/README.md) · [Tested static bundle](https://github.com/Datascifer/DataScience/releases/download/v1.4.0/dashboard-static.zip)

[Visualization galleries](gallery/README.md) · [CPU and CUDA benchmark protocol](../benchmarks/README.md)

Start at the repository root on Python 3.12. Use one clean virtual environment per profile. The reference platform is Linux CPU. The [versioned map](architecture.md) covers every phase. [GitDiagram](https://gitdiagram.com/datascifer/datascience) offers a selective live graph.

| Phase | Entry point | Inspect |
|---|---|---|
| 1 | [Exploration](../visualization/) | Distributions, fitted surfaces, 2D through four-variable scatter |
| 2 | [Probability](../probability/) and [inference](../statistical_analysis/) | Sampling, confidence intervals, diagnostics and power |
| 3 | [Classical ML](../machine_learning/) | Supervised evaluation, tuning and explanations |
| 4 | [Unsupervised ML](../unsupervised_learning/) | Cluster stability and embedding projections |
| 5 | [Time series](../time_series/) | Forecast intervals, anomaly detection and temporal backtests |
| 6 | [Advanced inference](../advanced_statistics/) | Survival, causal effects and posterior traces |
| 7 | [Neural models](../deep_learning/) | Learning curves, confusion matrices, ROC, precision-recall and Grad-CAM |
| 8 | [NLP](../nlp/) | Embeddings, ranking and routing |
| 9 | [Control](../reinforcement_learning/) | Returns, regret and policy diagrams |
| 10 | [Platform](../platform_lab/) | Binary, one-vs-rest, micro, macro and fold ROC, residuals and PCA |
| 11 | [Scientific ML](../research/xi_science.py) | Dynamics, spectral operators and a phantom |
| 12 | [Governance](../research/xii_governance.py) | Subgroup ROC, standardized partial AUC and model card |
| 13 | [Vision](../research/xiii_vision.py) | Segmentation, shape classification and saliency |
| 14 | [Graphs](../research/xiv_graphs.py) | Degree, centrality and node prediction |
| 15 | [Generation](../research/xv_generation.py) | Flow and diffusion samples, paired retrieval |
| 16 | [World models](../research/xvi_world.py) | Held-out trajectories and persistence errors |
| 17 | [Agents](../research/xvii_agents.py) | Running aggregates and audit decisions |
| 18 | [Finance](../research/xviii_finance.py) | Synthetic one-step forecasts and simulated tail losses |
| 19 | [Mathematics](../research/xix_math.py) | Transport marginals and Gram matrix checks |
| 20 | [Reproduction](../research/xx_reproduce.py) | Paired MSEs, bootstrap interval and generated report |

## Environment matrix

Run `python -m pip install -r requirements-PROFILE.txt` with a profile below, then `python -m pip check`. Use a new environment for each row. For Torch profiles install torch first from the CPU wheel index as in the workflow, adding torchvision for research. Do not combine all files. For example the core constraint selects SciPy 1.17.0 while inference and NLP require a version below 1.17. The CI constraints cover the core only. Version ranges in other profiles are not frozen across future installations.

| Profile | Command after installation |
|---|---|
| core | `python -m unittest discover -s tests -v` |
| inference | `python -m advanced_statistics.study`, then `python -m advanced_statistics.adjust` and the sampler commands in the module guide |
| neural | `python -m unittest discover -s deep_learning/tests -v` |
| nlp | `python -m unittest discover -s nlp/tests -v` |
| rl | `python -m unittest discover -s reinforcement_learning/tests -v` |
| platform | `python -m unittest discover -s platform_lab/tests -v` |
| research | `python -m unittest discover -s research/tests -v` |

The [Python/R workflow](../.github/workflows/test.yml) also runs independent Keras and Flax installations, R Torch, PostgreSQL 16 and R scripts. The [labs workflow](../.github/workflows/labs.yml) adds ONNX, two CPU workers, JAX and MCP. R checks read outputs from the corresponding Python commands. Follow the job order. Local PostgreSQL checks require TEST_POSTGRES_DSN pointing at a disposable database. Snowflake syntax is tested by translation only.

## Reading the results

The separate binary fit and multiclass class-1 score use different objectives. Micro ROC pools label indicators. Macro ROC weights each class equally and preserves vertical jumps. Fold bands show pointwise population standard deviation across five training folds. The held-out observations do not enter model selection. For the interactive plots open outputs/x/diagnostics.html and outputs/research-ci/research.html locally after running the tests. Color represents class in the platform panels.

Forecast MASE uses the training seasonal absolute difference as scale. A zero scale is undefined. Symmetric percentage error contributes zero when both values are zero. Confidence intervals for Welch comparisons use unequal variances. Tests compare against [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html), [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) and the [forecast accuracy definitions](https://otexts.com/fpp3/accuracy.html).

Use `python scripts/check_release.py` from a Git checkout to validate the [43 fixture digests](fixtures.json), source syntax, phase index and relative Markdown links. For any deliberate data change review the generated CSV and update the corresponding inventory row. The [research guide](../research/README.md) describes assumptions and non-production demonstrations. No live cloud, warehouse, Ollama, Julia, MATLAB or GPU verification is implied.
