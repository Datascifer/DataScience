# Configurable multivariable regression generator

The separate example `complex_regression.csv` has 240 observations, six
predictors, a continuous target, group_id and is_outlier metadata.
`generation_config.json` records the parameters. Generate custom data without
editing the script:

```bash
python -m data.generate_complex --seed 123 --n 1000 --features 12 --correlation .75 --interaction 2 --nonlinear 1 --noise .5 --missing-rate .08 --outlier-rate .03 --groups 25
```

The feature covariance is Toeplitz: entry (i,j) is rho raised to the absolute
distance between i and j. A multivariate normal draw produces correlated
features, with positive or negative rho allowed in (-.99,.99).
The response includes alternating linear coefficients, x1 × x2 interaction,
sin(2 × x3), a group random intercept, Gaussian noise, and injected outcome
contamination. Exact configured fractions (rounded down to integer counts)
are used for predictor missingness and outliers. Missing values are injected
after generating the target. Set interaction or nonlinear strength to zero to
remove that term; set noise/missing/outlier rates to zero for cleaner exercises.
The seed determines all randomness. Different dependency versions can affect
reproducibility; the JSON settings document the recipe, not the library versions.

Use the generated CSV with Phase III regression (including grouped splits):

```bash
python -m machine_learning.benchmarking.run --scenario regression --input outputs/synthetic_complex/complex_regression.csv --grouped --models ridge random_forest xgboost
```

The generated target and metadata must not be supplied as predictors. For
Phase IV use the dedicated clustering fixtures or explicitly extract only
predictors and recognized provenance fields. SQL shortcuts use a fresh
generated dataset with the same recipe.
