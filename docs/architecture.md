# DataScience architecture

[Interactive GitDiagram](https://gitdiagram.com/datascifer/datascience) · [Repository README](../README.md)

The external diagram is a generated overview. It can omit modules and show a cached version. Use the [complete phase index](release-guide.md) and these versioned maps for exact entry points.

```text
I–II data + statistics --> III–IV supervised + unsupervised --> V forecasting
     |                           |                                 |
     +--> VI inference           +--> VII neural --> VIII NLP, IX control
     |                           |
     +--> X local operations     +--> XI–XX scientific and applied research
                                      |
                               metrics + plots + reproducibility
```

The arrows indicate a suggested learning order. Environments are independent.

## Phase I: Data, exploration and modeling

```text
                    +---------------------------+
                    |    INPUT DATA / FIXTURES  |
                    +-------------+-------------+
                                  |
                 +----------------+----------------+
                 |                                 |
      +----------v-----------+          +----------v-----------+
      | generate_synthetic.py|          |   User-supplied CSV  |
      | NumPy / deterministic|          |   matching schema    |
      +----------+-----------+          +----------+-----------+
                 |                                 |
                 v                                 |
      +----------------------+                     |
      | data/synthetic/*.csv |                     |
      +----------+-----------+                     |
                 +----------------+----------------+
                                  |
                                  v
                   +-----------------------------+
                   | pandas / Polars / R readers |
                   | Independent analysis paths  |
                   +--------------+--------------+
                                  |
          +-----------------------+-----------------------+
          |                       |                       |
          v                       v                       v
 +----------------+      +----------------+     +--------------------+
 | PREPARATION    |      | VISUALIZATION  |     | MODELING           |
 | pandas / Polars|      | 1, 2, 3, 4 vars|     | regression         |
 | clean / join   |      | Python / R     |     | clustering + PCA   |
 | aggregate      |      | plot helpers   |     | scikit-learn / R    |
 +--------+-------+      +--------+-------+     +----------+---------+
          |                       |                        |
          +-----------------------+------------------------+
                                  |
                                  v
                   +-----------------------------+
                   | outputs/ (local, ignored)   |
                   | CSV metrics, PNG, HTML      |
                   +-----------------------------+

       tests/test_templates.py verifies data, model and plot behavior
```

The preparation path is optional; visualization and modeling templates can
read their scenario CSVs directly. The modeling examples use scikit-learn;
R implements visualization and clustering counterparts. The Python-only
regression analysis compares held-out additive and interaction-aware models.

## Navigation

| Component | Entry point | Output |
|---|---|---|
| Data generation | [data/generate_synthetic.py](../data/generate_synthetic.py) | Six deterministic CSV datasets |
| Data preparation | [data/preparation.py](../data/preparation.py) | Cleaned and aggregated CSV data |
| Exploration | [visualization/](../visualization/) | Static PNG and interactive offline Plotly HTML |
| Modeling | [analysis/](../analysis/) | Model metrics, cluster assignments and diagnostics |
| Python plotting helpers | [visualization/common.py](../visualization/common.py) | Shared plot-export and CLI helpers |
| R plotting helpers | [visualization/r_helpers.R](../visualization/r_helpers.R) | Shared fixture reading and image output |
| Verification | [tests/test_templates.py](../tests/test_templates.py) | Reproducibility, model and plotting tests |

Do not treat a diagram as evidence of real-world model quality or causal
relationships. See the code and fixture dictionaries for exact details.

## Phase II: Probability and statistical inference

```text
                   +-----------------------------+
                   | data/generate_phase_ii.py   |
                   | NumPy, fixed-seed scenarios |
                   +--------------+--------------+
                                  |
                                  v
                   +-----------------------------+
                   | data/synthetic/phase_ii/    |
                   | distributions, joint data,  |
                   | inference, diagnostics      |
                   +--------------+--------------+
                                  |
                     +------------+------------+
                     |                         |
                     v                         v
          +----------------------+    +----------------------------+
          | probability/         |    | statistical_analysis/      |
          | -------------------- |    | -------------------------- |
          | distributions        |    | descriptive                |
          | sampling             |    | inference                  |
          | multivariate         |    | diagnostics                |
          +----------+-----------+    +-------------+--------------+
                     |                              |
                     +--------------+---------------+
                                    |
                                    v
                    +-----------------------------+
                    | SciPy / Statsmodels / R      |
                    | Matplotlib / Seaborn / Plotly|
                    | ggplot2 and base R           |
                    +--------------+--------------+
                                   |
     +-----------------------------+------------------------------+
     |                             |                              |
     v                             v                              v
 +---------------+          +--------------+          +------------------+
 | Probability   |          | Inference    |          | Prospective      |
 | PMF/PDF/CDF   |          | effects / CI |          | power planning   |
 | CLT & sampling|          | AIC/BIC, Q-Q |          | no data needed   |
 +-------+-------+          +------+-------+          +---------+--------+
         |                         |                            |
         +-------------------------+----------------------------+
                                   |
                                   v
                      +--------------------------+
                      | outputs/phase_ii/        |
                      | outputs/r/phase_ii/      |
                      +--------------------------+

       tests/test_phase_ii.py verifies calculations and plot creation
```

The power-planning module has no dependence on a synthetic CSV; the
other Phase II modules use the appropriate fixture. The statistical routines
report uncertainty, effects and assumptions rather than treating p-values
alone as conclusions. Refer to the [Phase II data dictionary](../data/synthetic/phase_ii/README.md),
[probability guide](../probability/README.md) and
[statistical analysis guide](../statistical_analysis/README.md).


## Phase III: Classical machine learning

```text
                +----------------------------------+
                | data/generate_phase_iii.py       |
                | 11 fixtures / 2,640 default rows |
                +----------------+-----------------+
                                 |
                                 v
                +----------------------------------+
                | common.py: features / target     |
                | exclude metadata, split groups  |
                +----------------+-----------------+
                                 |
                  +--------------+---------------+
                  |                              |
                  v                              v
     +---------------------------+      +----------------------+
     | TRAINING DATA (75%)       |      | HOLDOUT DATA (25%)   |
     | CV split; fold-only fit   |      | No tuning / selection|
     +-------------+-------------+      +-----------+----------+
                   |                                |
                   v                                |
     +-----------------------------+                |
     | preprocessing/pipelines.py  |                |
     | impute / scale / encode     |                |
     | selection / resampling      |                |
     +-------------+---------------+                |
                   |                                |
        +----------+----------+                     |
        |                     |                     |
        v                     v                     |
 +--------------+      +-------------------+        |
 | CLASSIFIERS  |      | REGRESSORS        |        |
 | logistic/NB  |      | linear / robust   |        |
 | SVM/KNN/tree |      | kernel / GLM      |        |
 +------+-------+      +---------+---------+        |
        |                        |                  |
        +------------+-----------+                  |
                     v                              |
         +-----------------------+                  |
         | ensemble.py           |                  |
         | forests / boosting    |                  |
         | XGB / LGBM / CatBoost  |                  |
         | voting / stacking     |                  |
         +-----------+-----------+                  |
                     |                              |
                     v                              |
        +-------------------------+                 |
        | TRAINING CV comparison  |                 |
        | rank macro F1 or RMSE   |                 |
        | select / refit winner   |                 |
        +------------+------------+                 |
                     +-----------+------------------+
                                 v
         +-----------------------------------------+
         | HOLDOUT: metrics / predictions / plots  |
         | timings / Python allocations/model size |
         +--------------------+--------------------+
                              |
            +-----------------+------------------+
            |                                    |
            v                                    v
  +-----------------------+          +-------------------------+
  | outputs/phase_iii/    |          | Optional local MLflow   |
  | PNG / HTML / CSV/JSON |          | SQLite + local artifacts|
  +-----------------------+          +-------------------------+
```

Additional training-only workflows demonstrate feature selection, nested CV,
hyperparameter optimization, imbalance mitigation, probability calibration
and threshold selection; post-hoc interpretation uses permutation importance,
PDP/ICE and SHAP. Native categorical CatBoost and the R numerical workflow
are independent entry points. There is no cloud execution.

| Entry point | Purpose |
|---|---|
| [Machine learning guide](../machine_learning/README.md) | Model catalog, CLI commands, limitations |
| [Fixture dictionary](../data/synthetic/phase_iii/README.md) | Eleven synthetic scenarios |
| [Benchmark](../machine_learning/benchmarking/run.py) | Training CV and held-out evaluation |
| [Feature engineering](../machine_learning/feature_engineering/run.py) | Interaction and selection comparison |
| [Optimization](../machine_learning/model_selection/tuning.py) | Grid, random, Optuna, nested CV |
| [Imbalance](../machine_learning/evaluation/imbalance.py) | Resampling and calibration |
| [Explainability](../machine_learning/explainability/run.py) | Permutation, PDP/ICE, SHAP |
| [Tests](../tests/test_phase_iii.py) | Python numerical and integration checks |


## Phase IV: Advanced unsupervised learning


```text
 +---------------------------+    +------------------------------+
 | generate_phase_iv.py      |    | generate_complex.py          |
 | 10 fixtures / fixed seed  |    | seed / covariance / x1*x2    |
 | shapes / noise / manifold |    | nonlinear / groups / missing |
 +-------------+-------------+    +---------------+--------------+
               |                                  |
               v                                  +-----------------+
 +------------------------------+                 |                 |
 | Numeric input validation     |                 v                 v
 | x1..xp only; drop metadata   |       +----------------+   +---------------+
 | median fill / standardize    |       | CSV + JSON     |   | SQLite memory |
 +--------------+---------------+       | regression data|   | SQL shortcuts |
                |                       +----------------+   +-------+-------+
          +-----+---------------------+                              |
          |                           |                              v
          v                           v                   +------------------+
 +------------------------+  +---------------------------+| CSV query outputs|
 | CLUSTERING (14)        |  | REPRESENTATIONS (11)      |+------------------+
 | centroid / hierarchy   |  | PCA / SVD / ICA / NMF     |
 | DBSCAN/HDBSCAN/OPTICS   |  | kernel PCA / random proj  |
 | mixtures / exemplars   |  | t-SNE / UMAP / graph / MDS |
 +-----------+------------+  +-----------+---------------+
             |                           |
             v                           v
 +------------------------+  +----------------------------+
 | clusters / noise       |  | trustworthiness / kNN      |
 | coverage / silhouette  |  | distance-rank correlation  |
 | ARI/NMI only post-fit   |  | weights and coordinates    |
 +-----------+------------+  +------------+---------------+
             |                            |
             +--------------+-------------+
                            |
                   +--------v----------+
                   | Visual diagnostics|
                   | 2D/3D projections |
                   | PNG / offline HTML|
                   +--------+----------+
                            |
                            v
                +--------------------------+
                | outputs/phase_iv/        |
                | R counterpart: outputs/r|
                +--------------------------+

   Independent refits -> overlapping subsamples -> stability ARI + coverage
   Parameter sweeps   -> elbow, density sensitivity, GMM AIC / BIC
   tests/test_phase_iv.py -> schema, algorithms, metrics, plots, SQL
```

| Component | Entry point |
|---|---|
| Clustering | [unsupervised_learning/clustering/run.py](../unsupervised_learning/clustering/run.py) |
| Dimensionality reduction | [unsupervised_learning/dimensionality_reduction/run.py](../unsupervised_learning/dimensionality_reduction/run.py) |
| Stability and sensitivity | [unsupervised_learning/evaluation/stability.py](../unsupervised_learning/evaluation/stability.py) |
| Synthetic data | [data/synthetic/phase_iv/README.md](../data/synthetic/phase_iv/README.md) |
| Configurable generator | [data/generate_complex.py](../data/generate_complex.py) |
| SQL shortcuts | [sql/README.md](../sql/README.md) |
| Usage and limitations | [unsupervised_learning/README.md](../unsupervised_learning/README.md) |

Reference labels and latent coordinates join only after fitting, for metrics and
visuals. Clustering fits original standardized inputs rather than the display
projection; NMF has its own nonnegative-input path. No external data or cloud
services are used.

## Phase V: Time series and temporal validation


```text
 +------------------------------------+
 | data/generate_phase_v.py           |
 | seed / trend / season / AR / noise |
 | regimes / variance / anomalies    |
 +-----------------+------------------+
                   |
                   v
 +------------------------------------+
 | DAILY CSV: schema / ordered dates  |
 | truth metadata kept separate       |
 +-----------------+------------------+
                   |
       +-----------+-----------+-------------------------------------+
       |                       |                                     |
       v                       v                                     v
 +-----------+         +-------------------+                +--------------------+
 | POINT    |         | CONDITIONAL       |                | ANOMALY / BREAK    |
 | FORECAST |         | VARIANCE          |                | DETECTION          |
 | 16 models|         | constant/EWMA/GARCH|               | 3 causal / 2 offline|
 +-----+-----+         +----------+--------+                +----------+---------+
       |                          |                                    |
       v                          v                                    v
 +-----------------------+   +------------------+            +-------------------+
 | DEVELOPMENT ONLY      |   | Rolling one-step |            | Training-only     |
 | temporal folds        |   | variance, QLIKE  |            | frozen detector   |
 | train -> gap -> valid |   | proxy vs truth   |            | online scores     |
 | choose CV winner      |   +------------------+            | offline PELT/Binseg|
 +----------+------------+                                   +---------+---------+
            |                                                          |
            v                                                          |
 +-----------------------+                                             |
 | final refit / gap     |                                             |
 | --> untouched holdout |                                             |
 | MAE/RMSE/MASE/interval|                                             |
 +-----------+-----------+                                             |
             +---------------------------+-----------------------------+
                                         v
                         +-------------------------------+
                         | temporal plots / CSV / HTML   |
                         | ACF/PACF/STL (retrospective)   |
                         | outputs/phase_v/              |
                         +-------------------------------+

  SQLite shortcuts -> DuckDB / PostgreSQL / Snowflake SQL dialects
                  -> native DuckDB + translation parity
                  -> optional native PostgreSQL in disposable CI service

  Python + R verification -> .github/workflows/test.yml
  Base R forecasting + temporal test -> tests/r/test_phase_v.R
```

[Forecasting](../time_series/forecasting/backtest.py) ·
[Variance](../time_series/volatility/backtest.py) ·
[Point anomalies](../time_series/anomalies/detect.py) ·
[Retrospective change points](../time_series/anomalies/change_points.py) ·
[Data dictionary](../data/synthetic/phase_v/README.md) ·
[SQL dialects](../sql/dialects/README.md) ·
[Phase V tests](../tests/test_phase_v.py).

Future-known regressors require explicit availability at forecast origin;
future companion observations and synthetic truth never enter the forecasts.
For point anomaly detection, actual observations are received sequentially.
A retrospective segmentation or decomposition is not an online forecast.

## Phase VI | [Inference](../advanced_statistics/)

```text
study.generate --+--> study.analyze --> estimates + charts + CSV --> study.R
                 +--> adjust --> DoWhy backdoor estimate
                 +--> bayes  --> PyMC chains --> ArviZ traces + diagnostics
```

## Phase VII | [Deep learning](../deep_learning/)

```text
                  +---- seeded tensor fixtures ----+
                  |                                |
                  v                                v
      models.py + lab.py                    train.py (MLP)
      /      |        \                   /       |       \
  vision  sequences   graphs           loaders   Optuna    baseline
      \      |        /                   \       |       /
       29 step checks                     best validation fit
             |                             |             |
         models.csv                    best.pt      SQLite + MLflow
                                           |             |
                                        plots.py     compare.sql

    Keras / Flax --> frameworks.py       R Torch --> torch.R
```

### CNN with self-attention

```mermaid
flowchart LR
  A[16 x 16 image] --> B[Convolution and pooling]
  B --> C[16 spatial tokens]
  C --> D[Position embedding]
  D --> E[Two attention heads]
  E --> F[Mean pooling]
  F --> G[Two logits]
  E --> H[Attention map]
  G --> I[Class gradient]
  B --> J[Grad-CAM]
  I --> J
```

## Phase VIII | [NLP and retrieval](../nlp/)

```text
                           corpus.py
                       /       |       \
               embeddings   language    retrieval
               /   |   \     /    \      /      \
            SGNS GloVe FT  BERT   GPT  SQLite  product ID
                            |      |       \     /
                           LoRA   MoE     reranking
                                             |
                                  extract or local Ollama
                                             |
                                 check duration + citation
                                             |
                                  results.csv --> check.R
```


```mermaid
flowchart LR
    Q[Question] --> I{Single known intent and product code?}
    I -->|No| U[Abstain]
    I -->|Yes| V[Cosine top ten]
    I -->|Yes| P[Product lookup]
    V --> R[Merge and rerank]
    P --> R
    R --> M{Product and topic match?}
    M -->|No| U
    M -->|Yes| E[Extract or generate duration]
    E --> C{Exact evidence match?}
    C -->|Yes| A[Answer and source key]
    C -->|No| U
```

## Phase IX | [Reinforcement learning](../reinforcement_learning/)

```text
       Courier MDP                         Tank level
       /    |     \                             |
   solver  live   logged routes          DDPG / TD3 / SAC
      |    agents   |      |                    |
      |      |    BC/CQL  fitted model          |
      +------+-------+------+-------------------+
                         |
                paired evaluation      bandits + games
                         |                    |
                         +------- run.py -----+
                                    |
                  SQLite / MLflow / PNG / CSV
                                    |
                              base R checks
```


```mermaid
flowchart LR
    A[Seeded route generator] --> B[Fixed transition dataset]
    B --> C[Behavioral cloning]
    B --> D[Conservative Q-learning]
    B --> E[Learned transition table]
    E --> F[Backward induction]
    C --> G[Paired evaluation]
    D --> G
    F --> G
    H[Online policies] --> G
    I[Exact optimal policy] --> G
    G --> J[Seed stability and return plots]
```

## Phase X | [Platform](../platform_lab/)

```text
seed -> Pandera -> Polars -> Parquet -> DuckDB -> split
                    train -> Optuna -> ONNX -> FastAPI
                  held out -> ROC + scatter -> R checks
                          -> Dask drift -> MLflow + manifest
```

## Phases XI–XX | [Research runner](../research/)

```text
                         seed + output directory
                                   |
     +-----------------------------+---------------------------+
     |                             |                           |
 XI  scientific solvers      XIV graph models            XVII agents
 XII group ROC + audit       XV  flow + diffusion        XVIII portfolios
 XIII segmentation           XVI latent dynamics         XIX transport
     |                             |                           |
     +----------------------- XX paired study -----------------+
                                   |
                scatter CSV + PNG + HTML + report + manifest
                                   |
                        Python checks + R replay
```

[Interactive GitDiagram](https://gitdiagram.com/Datascifer/DataScience) may lag draft branches. The map above groups independent modules. Phase XX compares its own independent samples.

```mermaid
flowchart LR
    A[Seed] --> B[Research modules]
    B --> C[Phase metrics and tensors]
    B --> D[Scatter coordinates]
    D --> E[PNG and interactive HTML]
    D --> F[R validation]
    C --> G[Report and manifest]
    E --> G
    G --> H[Python integrity checks]
```

## v1.1.0 benchmark and gallery paths

The [gallery](gallery/README.md) contains eight static previews. The [benchmark protocol](../benchmarks/README.md) describes the separate CPU and CUDA paths. This map supplements the live GitDiagram, which can omit workflow files.

```mermaid
flowchart TD
    A[Phase VII fixtures and models] --> B[Benchmark runner]
    B --> C[CPU matrix in pull requests]
    B --> D[Manual CUDA parity on main]
    C --> E[R summary verification]
    D --> F[R device verification]
    F --> G[CUDA workflow artifact]
    E --> H[CPU archive and latency chart]
    I[Gallery previews] --> J[Image validation]
    J --> K[Release checks]
    H --> K
    K --> L[Versioned GitHub release]
```

[Validation jobs](../.github/workflows/labs.yml) · [CUDA dispatch](../.github/workflows/cuda.yml) · [Publication](../.github/workflows/release.yml)

## v1.2.0 dashboard templates

The [dashboard guide](../dashboards/README.md) maps the eight entry points. The [dashboard workflow](../.github/workflows/dashboards.yml) checks calculations, browser interactions, R reactivity and both web builds. The static release archive includes only the Vite pages.

```mermaid
flowchart TD
  G[Seeded solar generator] --> C[Daily site ledger]
  C --> P[pandas]
  C --> J[JavaScript metrics]
  C --> R[R Shiny]
  P --> S[Streamlit]
  P --> D[Dash]
  P --> Y[Python Shiny]
  J --> N[Next.js server report]
  J --> V[Vite static bundle]
  V --> O[React overview]
  V --> M[D3 matrix]
  V --> F[Observable Plot and ECharts]
```

## v1.3.0 private dashboard

[Deployment guide](../dashboards/private/README.md) · [Access checks](../dashboards/private/ledger/views.py) · [Schema](../dashboards/private/ledger/models.py) · [Compose](../dashboards/private/compose.yaml)

The private application runs independently. The public templates never connect to this database. The diagram supplements the generated GitDiagram view.

```mermaid
flowchart TD
  C[Validated CSV import] --> DB[(SQLite or PostgreSQL)]
  U[Browser] --> A[Django session and CSRF]
  A --> S[Assigned sites]
  DB --> S
  S --> W[Filtered readings]
  W --> H[HTML report]
  W --> E[Export permission required]
  E --> F[CSV response]
```

The local container stack waits for a healthy PostgreSQL service and successful migrations before starting Gunicorn. The production profile expects an external HTTPS endpoint and PostgreSQL certificate verification.

## v1.4.0 managed identity and HTTPS

The [production guide](../dashboards/private/DEPLOYMENT.md) describes two independent identities. OpenID Connect authenticates staff. An optional Azure managed identity authenticates the application to PostgreSQL. The static dashboard examples remain public.

```mermaid
flowchart TD
  U[Browser] --> T[HTTPS ingress]
  T --> D[Django]
  D --> I[OIDC provider and MFA]
  I --> C[Verified ID token and MFA context]
  C --> B[Issuer and subject binding]
  B --> S[Site and export checks]
  S --> P[PostgreSQL over TLS]
  A[Azure managed identity] --> R[Database runtime role]
  R --> P
```

[Session checks](../dashboards/private/current/identity.py) · [Database adapter](../dashboards/private/current/azure_pg/base.py) · [Deployment validator](../dashboards/private/ledger/management/commands/validate_deployment.py) · [Identity tests](../dashboards/private/ledger/test_identity.py)
