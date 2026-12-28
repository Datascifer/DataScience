"""Offline smoke tests and numerical checks (run with unittest)."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from data.generate_synthetic import DATA_DIR, generate, write_datasets
from data.preparation import pandas_workflow, polars_workflow
from visualization.univariate import python_templates as univariate
from visualization.bivariate import python_templates as bivariate
from visualization.three_variables import python_templates as three
from visualization.four_variables import python_templates as four
from analysis.clustering import python_templates as clustering
from analysis.regression import python_templates as regression


class DataTests(unittest.TestCase):
    def test_reproducible_schema_and_committed_data(self):
        frames = generate()
        self.assertEqual(len(frames), 6)
        with tempfile.TemporaryDirectory() as temp:
            write_datasets(Path(temp))
            for name, frame in frames.items():
                self.assertEqual(len(frame), 240)
                pd.testing.assert_frame_equal(frame, generate()[name])
                regenerated = pd.read_csv(Path(temp) / f"{name}.csv")
                committed = pd.read_csv(DATA_DIR / f"{name}.csv")
                pd.testing.assert_frame_equal(regenerated, committed, check_exact=False,
                                              rtol=1e-7, atol=1e-7)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            generate(n=30)

    def test_synthetic_relationships(self):
        frames = generate()
        corr = frames["bivariate"].corr()["x"]
        self.assertGreater(corr["linear_positive"], .8)
        self.assertLess(corr["linear_negative"], -.8)
        self.assertLess(abs(corr["independent"]), .2)

    def test_preparation_backend_parity(self):
        path = DATA_DIR / "preparation.csv"
        pd_clean, pd_summary = pandas_workflow(path)
        pl_clean, pl_summary = polars_workflow(path)
        self.assertFalse(pd_clean.value.isna().any())
        self.assertEqual(len(pd_clean), 240)
        for pd_frame, pl_frame in [(pd_clean, pl_clean), (pd_summary, pl_summary)]:
            self.assertEqual(list(pd_frame.columns), pl_frame.columns)
            for column in pd_frame.columns:
                expected = pd_frame[column].to_numpy()
                actual = np.array(pl_frame[column].to_list())
                if pd.api.types.is_numeric_dtype(expected):
                    np.testing.assert_allclose(expected, actual)
                else:
                    np.testing.assert_array_equal(expected, actual)

    def test_clustering_truth_excluded(self):
        df = generate()["clusters"]
        projected, metrics, variance = clustering.fit_clusters(df)
        without_truth, _, _ = clustering.fit_clusters(df.drop(columns="true_cluster"))
        for algo in ("kmeans", "dbscan", "agglomerative"):
            np.testing.assert_array_equal(projected[algo], without_truth[algo])
        self.assertGreater(variance.sum(), 0)
        self.assertLessEqual(variance.sum(), 1)
        self.assertGreater(metrics.loc[metrics.algorithm == "kmeans",
                                       "adjusted_rand_index_including_noise"].iloc[0], .9)

    def test_regression_holdout(self):
        frames = generate()
        for scenario, predictors in [("three_variables", ["x", "z"]),
                                     ("four_variables", ["x", "z", "w"])]:
            metrics, pred = regression.compare_models(frames[scenario], predictors)
            self.assertEqual(len(pred), 60)
            self.assertTrue(np.isfinite(metrics.rmse).all())
            self.assertLess(metrics.rmse.iloc[1], metrics.rmse.iloc[0])


class PlotTests(unittest.TestCase):
    def test_all_visualization_backends(self):
        frames = generate()
        for name, module in [("distributions", univariate), ("bivariate", bivariate),
                             ("three_variables", three), ("four_variables", four)]:
            for backend, plot in module.BACKENDS.items():
                with self.subTest(scenario=name, backend=backend), tempfile.TemporaryDirectory() as temp:
                    out = Path(temp)
                    plot(frames[name], out)
                    artifacts = list(out.iterdir())
                    self.assertTrue(artifacts)
                    for artifact in artifacts:
                        self.assertGreater(artifact.stat().st_size, 1000)
                        self.assertEqual(artifact.suffix, ".html" if backend == "plotly" else ".png")

    def test_clustering_and_regression_plots(self):
        frames = generate()
        projected, _, _ = clustering.fit_clusters(frames["clusters"])
        _, predictions = regression.compare_models(frames["four_variables"], ["x", "z", "w"])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            clustering.matplotlib_plots(projected, out)
            clustering.seaborn_plots(projected, out)
            clustering.plotly_plots(projected, out)
            regression.plot_diagnostics(predictions, out)
            self.assertEqual(len(list(out.iterdir())), 4)
            for artifact in out.iterdir():
                self.assertGreater(artifact.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
