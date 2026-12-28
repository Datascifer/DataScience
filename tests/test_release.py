"""Independent numerical references and edge cases across modules."""

import unittest

import numpy as np
from scipy.stats import ttest_ind

from statistical_analysis.inference.python_templates import hedges_g, welch_ci
from time_series.forecasting.metrics import metrics


class ReleaseMath(unittest.TestCase):
    def test_welch(self):
        a = [1, 2, 4, 9, 21]
        b = [3, 3, 4]
        expected = ttest_ind(a, b, equal_var=False).confidence_interval(0.90)
        np.testing.assert_allclose(welch_ci(a, b, 0.9), expected)
        self.assertAlmostEqual(hedges_g(a, b), -hedges_g(b, a))

    def test_bad_groups(self):
        for f in (hedges_g, welch_ci):
            for a in ([1], [1, np.nan], [1, 1]):
                with self.assertRaises(ValueError):
                    f(a, [0, 0])

    def test_scale_invariance(self):
        for scale in (1.0, 1e-16, 1e8):
            scores = metrics([scale], [0], [0, scale], 1)
            self.assertAlmostEqual(scores["smape_percent"], 200)
            self.assertAlmostEqual(scores["mase"], 1)

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            metrics([], [], [0, 1], 1)
        with self.assertRaises(ValueError):
            metrics([1], [0], [0, 1], 1.5)
