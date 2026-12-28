# Visualization galleries

These static previews use synthetic data. Select a chart for more detail. The [phase guide](../release-guide.md) lists environments and commands for regenerating full-resolution and interactive outputs. The [benchmark archive](https://github.com/Datascifer/DataScience/releases/download/v1.1.0/cpu-benchmark.zip) includes a separate R latency chart and raw measurements.

## Model evaluation

[Phase X](../../platform_lab/) compares binary, one-vs-rest, micro, macro and fold ROC curves. Below them, inspect prediction errors and class overlap in feature space.

![ROC, prediction scatter, residuals, PCA and feature pairs](evaluation.png)

[Phase XII](../../research/xii_governance.py) isolates the low false-positive region. Crosses mark the operating point at threshold 0.5. AUC alone cannot establish group fairness.

![Group ROC curves and low false-positive detail](groups.png)

## Forecasts and learning

[Phase V](../../time_series/) separates the held-out horizon and errors from the observed history.

![Seasonal holdout forecast and errors](forecast.png)

[Phase VII](../../deep_learning/) connects loss and classification metrics with three projections of the same representations.

![Neural diagnostics and embedding projections](neural.png)

## Language and control

[Phase VIII](../../nlp/) compares embedding geometries, optimization traces, retrieval and routing.

![Word projections and retrieval comparisons](language.png)

[Phase IX](../../reinforcement_learning/) compares returns and policy behavior. The panels span distinct tasks with different reward scales.

![Control returns, regret and policies](control.png)

## Applied research

[Phase XIII](../../research/xiii_vision.py) compares the target mask with predicted pixels. The activation map shows a separate attribution signal.

![Synthetic image, ground truth, segmentation and Grad-CAM](vision.png)

[Phases XI–XX](../../research/) combine simulated trajectories, graphs, generated samples and paired comparisons.

![Scientific and applied experiment panels](research.png)
