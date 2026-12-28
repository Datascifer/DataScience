# Phase III — Classical supervised machine learning

A reproducible, CPU-first reference suite for tabular classification and regression.
See the [fixture dictionary](../data/synthetic/phase_iii/README.md) and
[ASCII architecture](../docs/architecture.md#phase-iii-classical-machine-learning).
The synthetic examples are small enough for local experimentation, not evidence
of real-world superiority, clinical performance, or model scalability.

## A. Models and B. Ensembles / boosting

| Family | Classification | Regression |
|---|---|---|
| Control | Dummy (class prior) | Dummy (mean) |
| Linear | Logistic regression | OLS, ridge, lasso, elastic net, Bayesian ridge |
| Statistical | LDA, QDA; Gaussian, multinomial, Bernoulli, complement Naive Bayes | Poisson, Gamma and Tweedie GLMs (matching data support) |
| Robust | — | Huber, RANSAC, Theil-Sen |
| Distance / kernel | KNN, linear and RBF SVM | KNN, SVR, kernel ridge, Gaussian Nadaraya-Watson smoother, Gaussian process |
| Trees | Decision tree | Decision tree |
| Bagging & randomization | Bagging, random forest, extra trees | Bagging, random forest, extra trees |
| Boosting | AdaBoost, gradient boosting, histogram gradient boosting, XGBoost, LightGBM, CatBoost | Same families |
| Meta-estimators | Soft voting, stacking | Voting, stacking |

There are 20 ordinary classifiers and 26 ordinary regressors (including dummy
controls). Three count-specific classifiers and three support-specific GLMs
extend the catalog to 52 task-specific configurations; native categorical
CatBoost is a separate template. These counts are not counts of distinct
algorithm families. Model registry names are defined in
[classification.py](supervised/classification.py),
[regression.py](supervised/regression.py) and [ensemble.py](supervised/ensemble.py).

## Quick start

From the repository root, inside a virtual environment:

```bash
python -m pip install -r requirements-ml.txt
python -m data.generate_phase_iii
python -m machine_learning.benchmarking.run --scenario nonlinear --save-model
python -m machine_learning.benchmarking.run --scenario regression
python -m machine_learning.benchmarking.run --scenario multiclass --models xgboost lightgbm catboost
python -m machine_learning.benchmarking.run --scenario mixed --models logistic xgboost lightgbm catboost
python -m machine_learning.supervised.native_catboost
```

XGBoost is installed as the CPU package. Use `--no-boosters` with only the
base requirements for a scikit-learn benchmark, or choose models with
`--models`. Run `--help` on any module for its CLI options.

```bash
python -m machine_learning.benchmarking.run --scenario count_features --models multinomial_nb bernoulli_nb complement_nb
python -m machine_learning.benchmarking.run --scenario count_target --models dummy poisson_glm
python -m machine_learning.benchmarking.run --scenario positive_target --models dummy gamma_glm
python -m machine_learning.benchmarking.run --scenario tweedie_target --models dummy tweedie_glm
python -m machine_learning.benchmarking.run --scenario linear --grouped --no-boosters
python -m machine_learning.benchmarking.run --scenario linear --input path/to/matching.csv --models logistic
```

The last command is an example path, not an included file. The input must
have a numeric target (contiguous integer labels starting at zero for
classification), appropriate predictors and sufficient observations of each
class. Grouped evaluation also requires a populated `group_id`; groups must
be distinct between train and holdout, and between each training CV fold and
its validation fold. Stacking is disabled for grouped comparisons because its
internal CV does not receive group IDs in this template. Time-ordered data need
a different splitting strategy.

## C. Preprocessing and feature engineering

[Pipeline builder](preprocessing/pipelines.py) fits median numeric imputation,
scaling, categorical missing-value imputation, and unknown-category-safe
one-hot encoding inside each fold. Count-based NB uses nonnegative,
unscaled counts. Native categorical CatBoost has its own train-only fitting
path without one-hot encoding. Metadata such as `group_id` and
`is_outlier` are excluded from predictors.

```bash
python -m machine_learning.feature_engineering.run --scenario high_dimensional
python -m machine_learning.feature_engineering.run --scenario regression
```

Compare baseline, numeric pairwise interactions, univariate selection,
L1 embedded selection, and recursive feature elimination on training CV only.
The resulting features and scores are recorded in a CSV. The default high-
dimensional data has 24 inputs, including informative, redundant and noise
features; interactions can expand rapidly with more predictors.

## D. Validation, optimization and model diagnostics

```bash
python -m machine_learning.model_selection.tuning --trials 6
python -m machine_learning.evaluation.imbalance
python -m machine_learning.explainability.run
```

- **Benchmark:** 75/25 train/holdout (grouped split if requested). Rank
  candidates on training CV (macro F1 for classification, RMSE for regression).
  Fit the winning pipeline on the whole training set and evaluate only that
  winner on holdout. Voting and stacking wrap preprocessing inside each base
  estimator; inner stacking validation does not share a pre-fitted transformer.
- **Tuning:** bounded grid, randomized and Optuna search of logistic-regression
  regularization; separate nested grid CV and learning/validation curves.
  Search budgets differ, so this is a workflow demonstration rather than a
  fair comparison of optimizer efficiency.
- **Imbalanced classes:** compare plain logistic regression, class weighting,
  SMOTE and random undersampling on the training folds. Calibrate using sigmoid
  or isotonic regression, then choose a threshold by minority-class F1 on
  calibrated training out-of-fold scores. Report default and selected threshold
  held-out metrics. SMOTE here is for continuous numeric data, not one-hot
  categorical predictors; calibration curves show the default prediction rule.
- **Diagnostics:** accuracy, balanced accuracy, macro precision/recall/F1,
  weighted F1, ROC AUC, average precision, log loss and Brier score;
  multiclass ROC AUC is macro one-vs-rest. Regression uses MAE, RMSE and R².
  Matplotlib/Seaborn static diagnostics include confusion matrices, ROC/PR
  and calibration curves, 2D decision regions where valid, observed/predicted
  and residual plots. Plotly supplies an offline interactive CV leaderboard.
- **Explainability:** fixed random forest regression with held-out permutation
  importance, training-feature PDP/ICE, and SHAP beeswarm and feature
  contributions (on transformed features). Local SHAP additivity is tested.
  Correlated predictors can distort permutation/PDP interpretation. These
  explain predictions, not causation; do not reuse the holdout to tune models.

### Outputs and measurement

Outputs default to `outputs/phase_iii/` and are ignored by Git.
Benchmark scenarios each contain `training_cv.csv`,
`holdout_summary.json`, `holdout_predictions.csv`, plots, and optionally a
serialized joblib pipeline. CV fold standard deviations summarize score
dispersion; they are not confidence intervals. The winner's final-fit and
prediction wall time and CPU time, Python-tracked peak fit allocation, and
compressed model size are recorded. Final-fit wall clock includes tracemalloc
instrumentation; allocation metrics do not capture all native C/C++ memory,
and serialized bytes are not RAM consumption. Timings depend on the machine.
Models are examples for trusted local loading only; joblib is not safe for
untrusted model files.

### Optional local experiment tracking

```bash
python -m pip install -r requirements-tracking.txt
python -m machine_learning.benchmarking.tracking outputs/phase_iii/benchmark/nonlinear
```

This imports a completed benchmark's parameters, scores and three CSV/JSON
artifacts into a local MLflow SQLite store. It does not contact a cloud
tracking service or log the fitted model. Separate experiments should use
separate tracking databases if artifact storage policies differ.

### R counterparts

Install R, ggplot2 and rpart; optionally install ranger, glmnet, xgboost,
lightgbm and catboost following their respective R installation procedures.

```bash
Rscript machine_learning/supervised/r_templates.R classification
Rscript machine_learning/supervised/r_templates.R regression
```

The R template compares logistic/OLS, CART and available optional packages
on training folds, selects a winner, and saves its holdout score, package
availability and ggplot2 comparison. The R runtime was not available during
the Phase III Python verification; R code requires execution in an R environment.

## Verification

```bash
python -m unittest discover -s tests -v
```

Install the complete ML requirements to exercise booster, imbalance, Optuna
and SHAP tests; those optional tests otherwise skip with an explicit notice.
Later phases may extend to deeper unsupervised analysis, time series, Bayesian
modeling, causal inference, deep learning, distributed/GPU profiling and MLOps.
