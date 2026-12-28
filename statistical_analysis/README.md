# Phase II — Statistical inference and diagnostics

Run from the root after installing Python requirements and ggplot2 in R.

```bash
for module in descriptive inference diagnostics power; do
  python -m statistical_analysis.$module.python_templates
done
```

Or run individual modules, for example:

```bash
python -m statistical_analysis.inference.python_templates
python -m statistical_analysis.power.python_templates --alpha 0.05 --target 0.8
Rscript statistical_analysis/descriptive/r_templates.R
Rscript statistical_analysis/inference/r_templates.R
Rscript statistical_analysis/diagnostics/r_templates.R
Rscript statistical_analysis/power/r_templates.R
```

Python modules use their scenario CSV and accept `--input` where a dataset
is necessary. Each writes CSV output and PNG plots under `outputs/phase_ii/`.
R uses the shared Phase II fixtures and writes under `outputs/r/phase_ii/`.
The R examples use native R statistical functions; R and Python need not
agree exactly in defaults (for example, rank-test continuity corrections).
Python additionally reports the effect sizes and likelihood comparisons below.

## Test choice and assumptions

| Procedure | Null or target | Key conditions and limitations |
|---|---|---|
| One-sample t | Population mean = hypothesized value | Independent rows; normal data or adequate sample size and limited tails |
| Welch two-sample t | Difference of independent population means = 0 | Independent sampling within and between groups; no equal-variance requirement |
| Paired t | Mean within-subject difference = 0 | Independent pairs; approximate normality of paired differences |
| Classical one-way ANOVA | All population means equal | Independent residuals, similar variances, approximately normal within-group residuals |
| Mann–Whitney U | Equal distributions (rank-based comparison) | Independent observations; median interpretation needs additional shape assumptions |
| Kruskal–Wallis | Equal distributions across groups (rank-based) | Independent observations; not generally a pure test of means/medians |
| Pearson chi-square | Independence of categorical variables | Independent observations; use exact or simulation approaches when expected counts are small |

The diagnostic table includes variance, normality and expected-count checks.
A large diagnostic p-value does **not** establish that assumptions hold; review
the study design, residuals, sample size and plots. A small hypothesis-test
p-value is not the probability that the null is true and does not establish
practical importance or causation.

Report the estimand, estimate, uncertainty and study design:
- Group A mean and Welch A−B raw mean difference use t intervals; the paired
  confidence interval targets after−before differences. The effect-size columns
  for Welch and paired tests are standardized (Hedges' g and Cohen's dz);
  their CIs in this example are **raw-scale**, not CIs of the effect sizes.
- ANOVA eta-squared measures the sample variance fraction between groups.
  Mann–Whitney rank-biserial measures probability dominance with half credit
  for ties; its sign follows the A−B ordering. Kruskal–Wallis H-based eta-squared
  is a bounded-below rank effect estimate; Cramer's V measures contingency
  association strength.
- The three pairwise Welch tests are explicitly one comparison family and
  Holm-adjusted. The seven distinct example tests are demonstrations, not
  a single confirmatory analysis. Predefine primary endpoints and test families
  before inference; adjust for multiplicity as appropriate.

## Distribution fitting

Q-Q plots compare sample quantiles to a fitted normal; P-P plots compare
empirical plotting positions to fitted cumulative probabilities. Tail
deviations may be easier to inspect in Q-Q plots. Neither is a significance
test. AIC/BIC compare models fit by maximum likelihood to the **same positive
observations**, with location held fixed at zero for the positive-support
models. AIC/BIC rank these candidates; neither proves the generating law nor
measures held-out predictive performance. Do not apply naive fixed-parameter
KS p-values after estimating distribution parameters from the same sample.

## Prospective power

A balanced, independent, two-sided t-test example uses a specified standardized
effect, significance level and desired power. Round required sample size up
per group and account separately for attrition and design effects. For rare
numerical NaNs in extreme noncentral-t tails, the Python power template
uses conditional-normal quadrature over the chi-square denominator. Power is
the probability of rejecting a false null under the stated alternative and
assumptions. Type I error is rejection of a true null; Type II error is failure
to reject a false null (power = 1 − Type II error probability). This is a
prospective planning calculation, not observed post-hoc power.
