# Phase V — Time series, forecasting, volatility and anomaly detection

Time-ordered synthetic-data templates in Python, with base-R counterparts,
SQL dialect examples and automated validation. The datasets are invented and
daily; they are not real market, clinical or business time series.

[Data dictionary](../data/synthetic/phase_v/README.md) ·
[Architecture / GitDiagram](../docs/architecture.md#phase-v-time-series-and-temporal-validation) ·
[SQL dialects](../sql/dialects/README.md)

## Quick start

From the repository root, using Python 3.12 (CI-tested dependency constraints):

```bash
python -m pip install -c requirements-ci.txt -r requirements-ml.txt -r requirements-unsupervised.txt -r requirements-time-series.txt
python -m data.generate_phase_v
python -m time_series.forecasting.backtest --scenario trend_seasonal
python -m time_series.forecasting.backtest --scenario exogenous --models seasonal_naive sarimax arima
python -m time_series.forecasting.backtest --scenario multivariate --models naive autoregression var
python -m time_series.volatility.backtest
python -m time_series.anomalies.detect
python -m time_series.anomalies.change_points
python -m time_series.diagnostics.run
python -m sql.dialects.run
python -m unittest discover -s tests -v
```

Run all eight scenario workflows, including the optional XGBoost lag template:

```bash
python -m time_series.run_suite --include-xgboost
```

This runs the full applicable point model catalog on the seasonal scenario,
selected suitable models on six other point scenarios, conditional-variance
backtests on the volatility scenario, anomaly/change-point evaluation,
diagnostic plots and SQL dialect checks. It is not a grid search of every
model on every dataset. The constraint file pins direct/model-critical
versions used locally (including one psycopg binary counterpart for CI); it is
not a full cross-platform lockfile. A clean-install pip resolver dry run
was checked before publishing.

## 1. Forecast models (16 configurations)

| Key | Method |
|---|---|
| mean | History mean baseline |
| naive | Last observation |
| seasonal_naive | Last cycle repeated |
| drift | Last observation plus estimated global drift |
| ses | Simple exponential smoothing |
| holt | Holt linear trend |
| holt_winters | Additive trend and additive seasonality |
| autoregression | AutoReg, fixed small lag count |
| arima | ARIMA(1,1,1) |
| sarima | SARIMA(1,0,1) × (1,1,0,period) |
| sarimax | SARIMAX(1,0,0) × (1,0,0,period) with planned covariate |
| var | Two-variable VAR(2) |
| local_linear_trend | UnobservedComponents local linear trend |
| ridge_lags | Recursive Ridge with lag predictors |
| random_forest_lags | Recursive random forest with lag predictors |
| xgboost_lags | Recursive CPU XGBoost with lag predictors (opt in) |

Orders and smoothing/ML hyperparameters are illustrative fixed choices, not
automatically optimized for each data scenario. ARIMA and state-space
estimators return model-based 95% forecast intervals; AutoReg and VAR provide
their native intervals too. Other templates leave intervals undefined rather
than incorrectly claiming a nominal probability band. Coverage and mean width
are reported only when both interval bounds are available; native intervals
depend on model assumptions and are not calibrated guarantees.

SARIMAX requires `x_known` values for every forecast step including any gap.
In the supplied fixture these are planned calendar-like quantities available
before the origin. Do not use actually observed future weather, demand or
prices as if known; use a realistic scenario or covariate forecast instead.
VAR uses past target and companion observations; it recursively forecasts both
series and scores target only. Actual future companion values are never passed
to VAR. XGBoost requires the Phase III ML dependencies and is opt-in; the
three lagged models recursively use their own predictions, not actual future
targets. Comparing models with different information sets requires care.

## 2. Leakage-safe temporal validation

```bash
python -m time_series.forecasting.backtest --scenario trend_seasonal --period 7 --horizon 14 --folds 3
python -m time_series.forecasting.backtest --scenario trend_seasonal --horizon 14 --folds 3 --gap 3 --window 100
python -m time_series.forecasting.backtest --scenario trend_seasonal --input path/to/series.csv --models seasonal_naive arima
```

- Chronological nonoverlapping validation blocks with either expanding
  training windows or a bounded rolling window.
- Optional gap: fit ends before the embargo and the model forecasts through
  it without seeing actual observations. Leads count from the last observed
  training timestamp, so the first scored lead is gap + 1.
- The final horizon (and its preceding gap) stays outside selection. Each
  candidate is refit in each development fold. Choose the lowest mean CV MAE
  among candidates without recorded non-convergence; deterministic tie-break
  by model key. Evaluate only that selected model on the final holdout. The
  native MLE convergence flag is recorded when available; warnings are kept
  in the fold/holdout CSV. An unavailable convergence flag is not evidence
  of convergence. Inspect recorded warnings before relying on a model.
- Metrics include MAE, RMSE, symmetric MAPE (zero/zero defined as zero),
  seasonal MASE using the current training window's seasonal-naive error
  scale (undefined if the scale is zero), and native interval coverage/width.
  For zero/negative values, avoid ordinary MAPE; sMAPE has limitations too.
- CSVs store explicit dates, origins, fold numbers, lead, predictions,
  interval bounds, fit time, selection scores and holdout scores.

Do not tune the selected model after inspecting its final holdout. If you
need tuned models, define candidate orders/hyperparameters as additional
training-only candidates or use nested temporal CV.

## 3. Conditional variance / volatility (3 methods)

```bash
python -m time_series.volatility.backtest --origins 36 --window 180
```

Constant second moment, exponentially weighted moving average (EWMA) and
GARCH(1,1) via `arch` are refit/updated using past mean-zero synthetic
observations. Each origin predicts the next conditional variance, not the
next return or price. GARCH forecasts are evaluated on squared future
observations as a noisy variance proxy using QLIKE = log(v) + y²/v; lower is
better on the same observations. The simulation also exposes true positive
conditional variance as evaluation metadata and reports RMSE vs that
variance. Real data do not reveal true conditional variance. GARCH convergence
status and warnings are retained; a non-converged estimate should not be
trusted. The example is not an investment strategy or risk forecast for a
real asset.

## 4. Anomalies and change points (5 methods)

```bash
python -m time_series.anomalies.detect --scenario anomalies --contamination .04
python -m time_series.anomalies.change_points --scenario regime --n-breaks 2 --penalty 10
```

- **Point detections:** causal seasonal-residual threshold, Isolation Forest
  and LOF with novelty mode. Each feature uses the current observed reading
  and only previously observed readings (trailing median/MAD and seasonal
  difference). The scaler and detectors are frozen after the initial history.
  The declared contamination assumption is not computed from reference
  labels. LOF scores only unseen rows, not the training set. This is detection
  after a measurement arrives, not prediction of unknown future alarms.
  Precision, recall, F1, ROC AUC and average precision are available when
  synthetic labels exist; rates are undefined where mathematically required.
  AP/AUC are undefined on a single-class reference test segment.
- **Structural breaks:** PELT and binary segmentation with squared-error
  cost; PELT uses a declared penalty, binary segmentation a declared number
  of breaks. These fit retrospectively to the entire signal. They are not
  online detectors or timing forecasts. Match predicted boundaries to
  reference breakpoints one-to-one within a specified tolerance; do not count
  the final segment endpoint as a change. Segmentation penalties and
  counts are not chosen by reference labels.

## 5. Visual diagnostics

```bash
python -m time_series.diagnostics.run --scenario trend_seasonal --period 7
```

ADF (unit-root null) and KPSS (level-stationarity null) are reported with
lags and warnings; finite-sample results depend on model specification and
sampling behavior. KPSS p-values may be bounded by its tabulation range.
STL trends, seasonality and residuals, ACF and PACF are descriptive,
retrospective plots. They are not precomputed features for the forecasting
holdout, since retrospective smoothing can access future observations.

Matplotlib and Seaborn save static holdout forecasts, errors, CV fold heatmaps,
backtest origin plots, anomaly overlays, change-point plots and variance
curves. Plotly saves interactive forecast, anomaly-score and variance HTML
with embedded JavaScript. Generated outputs remain in ignored
`outputs/phase_v/`; the small synthetic CSVs and generation manifest are
committed.

## 6. R and automated validation

```bash
Rscript tests/r/test_phase_v.R
Rscript time_series/r_templates.R trend_seasonal 7 14
```

Base R includes naive, seasonal naive, drift, ARIMA, SARIMA, Holt-Winters,
expanding temporal backtests, final holdout, gap handling, STL and ACF/PACF
plots. Python provides the larger model catalog and anomaly/variance
workflows; R is not full algorithm parity. Rscript is absent in the local
Python execution environment. The automated R job runs Phase V numerical,
leakage and plot tests, plus selected earlier-phase R smoke scripts after
installing ggplot2, cluster and rpart.

The [GitHub Actions workflow](../.github/workflows/test.yml) defines independent
Python and R jobs. Python installs modeling dependencies under tested direct
constraints, runs the entire suite, then executes SQL dialect checks against
a disposable PostgreSQL 16 service. Native PostgreSQL tests require
`TEST_POSTGRES_DSN`; the local run explicitly skips that one test when absent.
The R smoke job tests earlier baseline R scripts but does not install every
optional R booster package. GitHub Actions results must be checked on the
PR before merging; local tests and CI configuration are not proof CI passed.

## 7. Fact-checking references

- [statsmodels time series analysis](https://www.statsmodels.org/stable/tsa.html)
- [statsmodels SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html)
- [statsmodels VAR](https://www.statsmodels.org/stable/vector_ar.html)
- [scikit-learn TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [scikit-learn novelty/outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [arch forecasting](https://arch.readthedocs.io/en/latest/univariate/forecasting.html)
- [ruptures documentation](https://centre-borelli.github.io/ruptures-docs/)
- [Snowflake QUALIFY](https://docs.snowflake.com/en/sql-reference/constructs/qualify)
- [GitHub Actions PostgreSQL service containers](https://docs.github.com/en/actions/use-cases-and-examples/using-containerized-services/creating-postgresql-service-containers)

The installed Python APIs and generated results were directly exercised.
Documentation may describe newer releases. No external empirical data,
commercial database, cloud training or live trading is required.
