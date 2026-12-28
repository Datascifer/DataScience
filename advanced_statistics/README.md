# Phase VI | Inference with known answers

Use a separate Python 3.12 environment for the Bayesian and causal dependencies.

```sh
pip install -r requirements-inference.txt
python -m advanced_statistics.study --n 1200 --seed 42 --effect 2
python -m advanced_statistics.adjust
python -m advanced_statistics.bayes nuts 1000
python -m advanced_statistics.bayes hmc 1000
python -m advanced_statistics.bayes metropolis 1000
Rscript advanced_statistics/study.R
```

The R checks need the default CSV and recommended R packages. The adjustment and sampler demos regenerate their own fixtures. See outputs/vi for estimates, survival plots, group scatter, trace panels and diagnostics.

Each column family is a separate experiment sharing some random draws. Never combine all columns as predictors. The binary exposure depends on x. Inverse probability weighting assumes overlap and a correct propensity model. The partially linear double ML example cross-fits two nuisance regressions. DoWhy adjusts for x and its sine transform. The two-period comparison has parallel untreated changes by construction. The independent instrument moves dose with no direct response path. These are simulation assumptions, not identification tests. Compare the randomized difference, spline GAM and random-intercept slope to the configured effect. The independent right-censoring example has log hazard coefficient 0.5. Power simulation uses a separate standardized effect of 0.4.

The hierarchical likelihood assumes known unit residual SD. Inspect every parameter's rank R-hat, effective sample sizes, trace mixing and applicable divergences before interpretation. Fifty draws in CI only check execution. Metropolis may mix slowly. Point estimates alone do not quantify uncertainty.

[PyMC](https://www.pymc.io/projects/docs/en/stable/api/samplers.html) |
[Statsmodels GAM](https://www.statsmodels.org/dev/gam.html) |
[DoWhy](https://www.pywhy.org/dowhy/main/user_guide/causal_tasks/estimating_causal_effects/effect_estimation_with_backdoor/regression_based_methods.html)
