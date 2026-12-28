# DataScience

```text
              y ^
                |                     .   *
                |               .  *
                |          *  .
                |      . *
                |  * .
                +------------------------------------> x

                    D A T A S C I E N C E
               Explore  /  Visualize  /  Model
```

**Phases I–XX · Python and R templates for data science and applied research**

[Managed identity, MFA and HTTPS validation](dashboards/private/DEPLOYMENT.md)

[Private dashboard · Django, PostgreSQL and Docker](dashboards/private/README.md)

[Dashboard templates · Python, R, JavaScript and TypeScript](dashboards/README.md)

[Visualization galleries](docs/gallery/README.md) | [Benchmarks and CUDA validation](benchmarks/README.md) | [v1.4.0](https://github.com/Datascifer/DataScience/releases/tag/v1.4.0)

[Versioned guide and visualization index](docs/release-guide.md) |
[Release notes](RELEASE.md) |
[Fixture inventory](docs/fixtures.json)

[Interactive architecture (GitDiagram)](https://gitdiagram.com/datascifer/datascience) |
[Architecture map (ASCII)](docs/architecture.md) |
[Data dictionary](data/synthetic/README.md) |
[Quick start](#python-quick-start) |
[Classical ML](machine_learning/README.md) |
[Advanced unsupervised learning](unsupervised_learning/README.md) |
[SQL shortcuts](sql/README.md) |
[Time series](time_series/README.md) |
[Tests](#tests)

A growing reference library for exploratory data analysis (EDA), visualization,
statistical modeling and machine learning in Python and R. Most examples use seeded synthetic data. The descriptive science panel includes packaged Iris measurements and an imaging phantom. Optional service integrations have separate prerequisites.
The existing legacy files are retained.

## Workflow

```text
 +--------------+   +---------------+   +--------------------------+
 | Synthetic CSV|-->| Read / inspect|-->| Explore / fit / evaluate |
 | or own data  |   | selected data |   | with Python or R         |
 +--------------+   +---------------+   +------------+-------------+
                                                     |
                                                     v
                                        +-------------------------+
                                        | PNG / HTML / CSV output |
                                        +-------------------------+
```

Open [the full ASCII architecture](docs/architecture.md) for component-level
paths or [GitDiagram](https://gitdiagram.com/datascifer/datascience) for the
interactive graph. GitDiagram may cache the default branch's diagram; the
checked-in text describes the repository at this revision.

## Choosing a template

A **variable** is a measured quantity. In supervised modeling a **predictor**
(feature) is an input and a **response** (target) is the outcome. A constraint
normally denotes a restriction in an optimization problem, not an axis.

| Scenario | Variables | Question | Templates |
|---|---|---|---|
| Univariate | One at a time | What does each distribution look like? | [univariate](visualization/univariate/) |
| Bivariate (2D) | x, y | Linear, nonlinear, negative or no systematic relationship? | [bivariate](visualization/bivariate/) |
| Trivariate (3 variables) | x, z → y | How does the response vary jointly with two predictors? | [three_variables](visualization/three_variables/) |
| Four-variable (4D) | x, z, w → y | How does the response change in a multivariable feature space? | [four_variables](visualization/four_variables/) |
| Clustering | x, z, w, v | Are there groups without using outcome labels? | [clustering](analysis/clustering/) |
| Regression | Two or three predictors → y | Do interactions improve held-out prediction? | [regression](analysis/regression/) |
| Data preparation | Numeric and categorical | Clean, transform, join and aggregate in pandas or Polars | [preparation](data/preparation.py) |

A four-dimensional dataset cannot be displayed as four independent axes on
ordinary screens; the examples use 3D position plus color, 2D position plus
color and size, and pairwise scatter matrices. PCA in the clustering example is
a visualization projection, not the space used for fitting the clusters.

## Repository map

For the complete 20-phase directory, see the [release guide](docs/release-guide.md). The tree below focuses on the introductory through time-series templates.

```text
data/
  generate_synthetic.py      # NumPy random generation and pandas CSV export
  preparation.py             # pandas and Polars equivalent workflows
  generate_phase_ii.py       # probability and inference fixtures
  generate_phase_iii.py      # classical ML fixtures
  generate_phase_iv.py       # advanced unsupervised fixtures
  generate_phase_v.py        # configurable daily time series
  generate_complex.py        # configurable multivariable data generation
  synthetic/                 # Phase I CSV files + Phase II subfolder
    phase_ii/                # distribution, joint, inference, diagnostic data
    phase_iii/               # 11 supervised-learning data scenarios
    phase_iv/                # 10 unsupervised-learning fixtures
    phase_v/                 # eight time-series fixtures
    complex/                 # parameterized regression recipe and sample
visualization/
  common.py                  # shared output helpers and command-line runner
  univariate/                # histograms, KDE, ECDF, box plots
  bivariate/                 # scatter, regression overlays, joint density
  three_variables/           # conditioned scatter, surface, 3D scatter, pair plot
  four_variables/            # four-variable encodings, correlation, scatter matrix
  r_helpers.R                # shared R data loading and plot export
analysis/
  clustering/                # K-means, DBSCAN, agglomerative, PCA
  regression/                # additive vs. interaction-aware regression
probability/
  distributions/            # theoretical and empirical PMFs, PDFs and CDFs
  sampling/                  # CLT, bootstrap and Monte Carlo
  multivariate/              # joint, marginal and conditional probability
statistical_analysis/
  descriptive/               # summary moments and correlations
  inference/                 # tests, effect sizes, confidence intervals
  diagnostics/               # Q-Q, P-P, likelihood, AIC and BIC
  power/                     # prospective sample-size and power analysis
machine_learning/
  supervised/               # classifiers, regressors, boosters, R counterparts
  preprocessing/            # leakage-safe pipelines
  feature_engineering/       # interactions and feature selection
  model_selection/           # grid/random/Optuna and nested CV
  evaluation/                # metrics, diagnostic plots, imbalance/calibration
  explainability/            # permutation importance, PDP/ICE, SHAP
  benchmarking/              # model comparison, optional local MLflow
unsupervised_learning/
  clustering/                # 14 clustering configurations
  dimensionality_reduction/  # 11 embeddings
  evaluation/                # partition metrics, stability, sensitivity
  visualization/             # static and interactive diagnostics
time_series/
  forecasting/              # chronological CV, 16 model configurations
  volatility/               # one-step GARCH/EWMA variance
  anomalies/                # causal point alarms and retrospective breaks
  diagnostics/              # STL, stationarity, ACF/PACF
  visualization/            # static and interactive temporal plots
sql/
  dialects/                  # DuckDB, PostgreSQL, Snowflake templates
  shortcuts.sql              # 13 SQL examples
  run_shortcuts.py           # local SQLite executor
docs/
  architecture.md            # ASCII architecture and interactive GitDiagram link
tests/
  test_phase_v.py            # forecasts, leakage invariants, SQL dialects
  r/test_phase_v.R            # base R numerical and plot tests
  test_phase_iv.py           # clustering, embeddings, generator and SQL
  test_phase_iii.py          # supervised ML and pipeline integration
  test_phase_ii.py           # probability and inference calculations / plots
  test_templates.py          # reproducibility, numerical checks and plot smoke tests
requirements.txt
requirements-ml.txt
requirements-tracking.txt
requirements-unsupervised.txt
requirements-time-series.txt
requirements-ci.txt
```

Every visualization scenario and clustering folder contains a
`python_templates.py` and `r_templates.R`. Python explicitly exposes separate
Matplotlib, Seaborn and Plotly functions. R uses ggplot2 and base R graphics.

## Python quick start

Use Python 3.12, and run all commands from the
repository root. Install dependencies in a virtual environment.

```bash
git clone https://github.com/Datascifer/DataScience.git
cd DataScience
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m data.generate_synthetic  # optional: six CSV files already included
```

Run the examples:

```bash
python -m visualization.univariate.python_templates
python -m visualization.bivariate.python_templates
python -m visualization.three_variables.python_templates
python -m visualization.four_variables.python_templates
python -m analysis.clustering.python_templates
python -m analysis.regression.python_templates --scenario three_variables
python -m analysis.regression.python_templates --scenario four_variables
python -m data.preparation
```

Choose only one visualization backend or output destination:

```bash
python -m visualization.four_variables.python_templates --backend plotly
python -m visualization.bivariate.python_templates --backend seaborn --output-dir outputs/custom
python -m data.preparation --backend polars
python -m data.generate_synthetic --seed 123 --n 1000 --output-dir outputs/custom_data
python -m visualization.bivariate.python_templates --input outputs/custom_data/bivariate.csv
```

The default backend is `all`. Matplotlib and Seaborn save PNGs;
Plotly saves standalone interactive HTML with embedded JavaScript. Open the
HTML in a browser to rotate 3D plots or inspect points. Outputs are generated in
`outputs/`, which is ignored by Git.

## R quick start

Install R and install ggplot2 once in an R session:

```r
install.packages("ggplot2")
```

From a terminal in the repository root:

```bash
Rscript visualization/univariate/r_templates.R
Rscript visualization/bivariate/r_templates.R
Rscript visualization/three_variables/r_templates.R
Rscript visualization/four_variables/r_templates.R
Rscript analysis/clustering/r_templates.R
```

R charts are written under `outputs/r/`. Set environment variable
`DS_OUTPUT_DIR` to a different destination if desired.

## Reuse with real data

1. Start with [the data dictionary](data/synthetic/README.md).
2. Replace the CSV via `--input` (Python visualization and clustering) or edit
   the dataset path (R). Regression also accepts `--input`. Map column names to your schema.
3. Audit missingness, transformations, units, scaling and outliers before modeling.
4. In supervised tasks, fit preprocessing on training data only; do not use
   test outcomes or synthetic ground truth as model features.
5. For clustering, choose algorithms and parameters based on data structure;
   evaluate stability and use domain knowledge. Cluster indices are arbitrary.
   Compare non-noise silhouette together with the number of noise points.
6. Examine nonlinearities and interactions: Pearson correlation alone can miss
   nonlinear relationships, and visual association does not establish causation.

For regression, use the held-out test set rather than the fitted surface plot
to assess predictive quality. The surface itself is an exploratory fit of all
points, not a claim of generalization. All datasets and metrics here are
illustrative, not observations from a real population.

## Tests

For the core regression suite, install the additional packages below. The base quick start covers the introductory templates. See the [environment matrix](docs/release-guide.md) for separate Bayesian, NLP, neural and research environments.

```bash
python -m pip install -r requirements-core.txt
python -m pip check
python -m unittest discover -s tests -v
```

Tests check data generation, pandas/Polars equivalence, clustering label
exclusion, held-out regression and output creation by all Python plotting
backends. Tests produce plots in temporary directories.

## Phase II — Probability distributions and statistical inference

Adds SciPy and Statsmodels, four synthetic fixtures and seven Python/R scenario
folders while retaining all Phase I examples.

- [Probability distributions, sampling, and multivariate probability](probability/README.md)
- [Descriptive statistics, inference, diagnostics, and power](statistical_analysis/README.md)
- [Phase II synthetic datasets](data/synthetic/phase_ii/README.md)

Generate fixtures with `python -m data.generate_phase_ii`; run the core
Python regression tests with `python -m unittest discover -s tests -v`.
Phase II outputs are generated under `outputs/phase_ii/`; R counterparts
write to `outputs/r/phase_ii/`. Plotting examples include static and offline
interactive charts. The data are wholly synthetic and all inference examples
are educational, not empirical findings.


## Phase III — Classical machine learning

Adds 11 synthetic datasets, an extensible classifier/regressor registry,
CPU XGBoost, LightGBM and CatBoost, leakage-safe pipelines, feature selection,
training-only model comparison, nested CV, grid/random/Optuna tuning,
imbalance mitigation, calibration, predictive diagnostics, SHAP and optional
local MLflow tracking.

- [Classical ML guide](machine_learning/README.md)
- [Phase III synthetic datasets](data/synthetic/phase_iii/README.md)
- [Phase III architecture](docs/architecture.md#phase-iii-classical-machine-learning)

```bash
python -m pip install -r requirements-ml.txt
python -m machine_learning.benchmarking.run --scenario nonlinear
python -m machine_learning.benchmarking.run --scenario regression
python -m unittest discover -s tests -v
```

Optional booster, Optuna, SHAP and imbalance tests require the ML dependencies.
Model performance on synthetic fixtures is educational, not evidence of
real-world generalization. R counterparts are provided for numeric classical
ML comparisons; verify them in an installed R environment.


## Phase IV — Advanced unsupervised learning and reusable data/SQL tools

Adds ten synthetic clustering and manifold fixtures, fourteen clustering
configurations, eleven dimensionality-reduction methods, explicit
noise-aware metrics, membership diagnostics, stability and parameter sweeps,
2D/3D plots, and R counterparts.

- [Advanced unsupervised learning guide](unsupervised_learning/README.md)
- [Phase IV data dictionary](data/synthetic/phase_iv/README.md)
- [Configurable complex data generator](data/synthetic/complex/README.md)
- [SQL shortcut scripts](sql/README.md)
- [Phase IV ASCII architecture](docs/architecture.md#phase-iv-advanced-unsupervised-learning)

```bash
python -m pip install -r requirements-ml.txt -r requirements-unsupervised.txt
python -m data.generate_phase_iv
python -m unsupervised_learning.clustering.run --scenario moons --k 2
python -m unsupervised_learning.dimensionality_reduction.run --scenario swiss_roll
python -m unsupervised_learning.evaluation.stability --scenario varying_density
python -m data.generate_complex --seed 123 --n 400 --features 8 --correlation .75
python -m sql.run_shortcuts
python -m unittest discover -s tests -v
```

Cluster labels and latent coordinates are strictly excluded from fitted inputs.
Internal scores and embeddings are exploratory, not proof of true populations.
All generated outputs are ignored by Git; small reference CSVs are included.
R execution requires an installed R runtime.


## Phase V — Time series, forecasting and anomaly detection

Adds eight configurable seeded daily series, 16 point-forecast configurations,
three conditional variance models, five anomaly/structural-break detectors,
chronological expanding or rolling backtesting with gaps and selected final
holdout, diagnostics, Matplotlib/Seaborn/Plotly visualizations, base R
counterparts and three additional SQL dialects.

- [Time-series guide](time_series/README.md)
- [Phase V data dictionary](data/synthetic/phase_v/README.md)
- [SQL dialects](sql/dialects/README.md)
- [Automated Python/R test workflow](.github/workflows/test.yml)
- [Phase V ASCII architecture](docs/architecture.md#phase-v-time-series-and-temporal-validation)

```bash
python -m pip install -c requirements-ci.txt -r requirements-ml.txt -r requirements-unsupervised.txt -r requirements-time-series.txt
python -m data.generate_phase_v
python -m time_series.run_suite --include-xgboost
python -m unittest discover -s tests -v
Rscript tests/r/test_phase_v.R
```

Forecast evaluation separates temporal training, development validation, and
final holdout. Point detection uses current and past observations only;
structural break detection and STL are explicitly retrospective. All data
and metrics are synthetic, not estimates of real-world performance. SQL
translation parity is distinct from native warehouse execution.

## Phase VI | [Advanced statistics](advanced_statistics/)

Run synthetic causal, survival, experimental and hierarchical studies with known effects.

## Phase VII | [Deep learning](deep_learning/)

Explore 29 compact PyTorch examples, seeded tensor datasets, a complete MLP training loop, and Keras, Flax and R Torch training checks. See the [GitDiagram guide and ASCII maps](docs/architecture.md).

## Phase VIII | [NLP, embeddings and retrieval](nlp/)

Train small offline language models, inspect embedding projections and compare vector search with identifier-aware retrieval on [seeded catalogue questions](data/synthetic/phase_viii/). See the [architecture guide](docs/architecture.md).

## Phase IX | [Reinforcement learning](reinforcement_learning/)

Compare tabular, neural and offline policies against an exact routing solution. Explore continuous control, contextual bandits and simultaneous games with [synthetic trajectories](data/synthetic/phase_ix/) and [architecture diagrams](docs/architecture.md).

## Phase X | [Local MLOps and data engineering](platform_lab/)

Run the synthetic pipeline, compare ROC curves and scatterplots, and serve a verified ONNX model locally.

## Phases XI–XX | [Research labs](research/)

Scientific ML, governance, computer vision, graph learning, generative models, world models, agents, quantitative finance, mathematics and reproducible studies. The [runner](research/run.py) generates offline plots, interactive scatterplots, per-phase datasets, model diagnostics and a paired benchmark report.
