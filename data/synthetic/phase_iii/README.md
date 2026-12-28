# Phase III synthetic data dictionary

Eleven deterministic CSV fixtures generated with NumPy, pandas and
scikit-learn, seed 44 by default, 240 observations each (2,640 total).
All data are artificial. Recreate or enlarge the examples:

```bash
python -m data.generate_phase_iii
python -m data.generate_phase_iii --n 1000 --seed 44 --output-dir outputs/custom_ml_data
```

The row count must be a multiple of four and at least 120. CSV floats are
rounded to eight decimal places. Fixed seeds support reproducibility within
a compatible package environment; different library versions can change
generated values. Some models (Gaussian processes, kernel methods, KNN)
become expensive as data grows, so do not treat large `--n` as a speed benchmark.

| CSV | Predictor columns | Target / special characteristics |
|---|---|---|
| linear.csv | x1, x2 | Binary classification, group_id split metadata |
| nonlinear.csv | x1, x2 | Two noisy half moons; binary nonlinear boundary |
| multiclass.csv | x1–x4 | Three classes, integer labels 0–2 |
| imbalanced.csv | x1–x3 | Minority label 1 (24 of 240 default rows) |
| mixed.csv | x1, x2, segment, region | Binary target, numeric/categorical missingness |
| count_features.csv | count_0–count_5 | Nonnegative Poisson feature counts with class-specific rates |
| high_dimensional.csv | x1–x24 | Binary classification, informative/redundant/noise inputs |
| regression.csv | x1–x4 | Continuous outcome, x1/x2 interaction, highly correlated x4, 5% outcome contamination |
| count_target.csv | x1, x2 | Nonnegative integer Poisson counts |
| positive_target.csv | x1, x2 | Strictly positive Gamma outcomes |
| tweedie_target.csv | x1, x2 | Zero or positive compound Poisson/Gamma outcomes |

Every file has a column named `target`. Predictors are input features;
`group_id` and `is_outlier` are synthetic metadata, never input features.
In `mixed.csv`, blank fields represent missing values; the categorical
columns represent arbitrary artificial categories, not populations.
`is_outlier` identifies deliberately contaminated outcomes for teaching but is
not used to filter the train or test set.

Use `--scenario` to determine the task and valid model names, and `--input`
to read a matching CSV. Choose the appropriate target support for GLMs and
nonnegative predictors for count-based Naive Bayes. Model quality on these
examples does not imply real-data performance or causal effects.
