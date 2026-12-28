# Synthetic datasets and data dictionary

All six CSV files contain 240 artificial observations generated using NumPy's
`default_rng(42)`; no real or personal data is included. Regenerate with
`python -m data.generate_synthetic` from the repository root. The committed
datasets were generated with NumPy 2.3.5 and pandas 2.2.3.

| File | Columns | Scenario |
|---|---|---|
| distributions.csv | normal, uniform, exponential, bimodal | Standard normal, bounded uniform, right-skewed exponential and two-mode Gaussian mixture |
| bivariate.csv | x, linear_positive, linear_negative, nonlinear, independent | Four responses to the same x; positive/negative slopes, quadratic curve, independent noise |
| three_variables.csv | x, z, y | Two continuous predictors and an interaction |
| four_variables.csv | x, z, w, y | Three continuous predictors and an interaction |
| clusters.csv | x, z, w, v, true_cluster | Four numeric features, three shuffled Gaussian groups and known labels |
| preparation.csv | observation_id, segment, value, quantity | Artificial grouping and missing values for cleaning, joins and aggregates |

## Generating relationships

- Bivariate: y-positive = 1.8x + error; y-negative = −1.5x + error;
  nonlinear = 0.7x² + error; independent = Gaussian noise.
- Three variables: y = 2x − z + 0.7xz + error.
- Four variables: y = 1.5x − z + 0.8w + 0.6xz + error.
- Clustering: labels 0, 1 and 2 correspond to known artificial centers, with
  independent Gaussian noise around each center. Exclude `true_cluster`
  from fitting and use it only to assess recovery of the artificial groups.
- Preparation: 10% of `value` entries are intentionally missing. The template
  performs median imputation for descriptive aggregation, not for modeling.

Values are unitless. Predictors x, z and w in the response datasets are generated
from uniform distributions. All errors above are independent mean-zero Gaussian
noise; exact noise scales and parameters appear in the generator.
