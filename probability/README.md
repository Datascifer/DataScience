# Phase II — Probability and sampling

Use the four reproducible Phase II fixtures described in the
[data dictionary](../data/synthetic/phase_ii/README.md).

| Module | Python | R |
|---|---|---|
| distributions | NumPy, SciPy, Matplotlib, Seaborn, Plotly | Base R probability functions, ggplot2 |
| sampling | NumPy, SciPy, Matplotlib, Seaborn | Base R, ggplot2 |
| multivariate | SciPy, Matplotlib, Seaborn, Plotly | Base R, ggplot2 |

Run from the repository root:

```bash
python -m data.generate_phase_ii
python -m probability.distributions.python_templates
python -m probability.sampling.python_templates
python -m probability.multivariate.python_templates
Rscript probability/distributions/r_templates.R
Rscript probability/sampling/r_templates.R
Rscript probability/multivariate/r_templates.R
```

The distributions and multivariate Python modules accept
`--backend matplotlib|seaborn|plotly|all`; sampling has a fixed static plot
workflow. All accept `--input` and `--output-dir`.

## Interpret the visualizations

A probability **mass** function (PMF) is for discrete outcomes. A
probability **density** function (PDF) is for continuous variables;
probabilities are areas under the density curve. A cumulative distribution
function (CDF) is the probability of a value at or below a threshold.

The CLT example standardizes independent exponential sample means using the
known mean and variance of Exp(1). Their distribution approaches the
standard normal as sample size increases. The observations themselves do
not become normal. The bootstrap uses independent resampling of observed
rows and reports a percentile interval rather than a universal guarantee.
Dependent/time-series data require a different resampling design.

Monte Carlo pi is a simulation-based estimate with an approximate Monte Carlo
normal interval. Its uncertainty arises from finite simulation, not measurement.

The conditional Gaussian formula uses **known** simulated parameters,
not a regression fitted to the plotted points. The shaded conditional 95%
interval describes possible Y outcomes for a given X; it is not a confidence
interval for the conditional mean. Marginals integrate over the other
variables; joint probabilities concern variables together.
