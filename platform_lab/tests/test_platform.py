import unittest

from fastapi.testclient import TestClient

from platform_lab.pipeline import generate, pa, run, validate
from platform_lab.service import app


class Platform(unittest.TestCase):
    def test_data(self):
        d = generate()
        self.assertTrue(d.equals(generate()))
        d.loc[0, "label"] = 10
        with self.assertRaises(pa.errors.SchemaError):
            validate(d)

    def test_roundtrip(self):
        metrics = run(track=True)
        self.assertGreater(metrics["shift_ks"], metrics["ks"])
        self.assertLess(metrics["mse"], metrics["mean_baseline_mse"])
        self.assertAlmostEqual(
            metrics["Macro"], sum(metrics[f"Class {i} vs rest"] for i in range(3)) / 3
        )
        client = TestClient(app)
        self.assertEqual(
            client.post("/predict", json={"features": [0]}).status_code, 422
        )
        self.assertAlmostEqual(
            sum(
                client.post("/predict", json={"features": [0] * 6}).json()[
                    "probabilities"
                ]
            ),
            1,
            places=5,
        )

    def test_roc_area_with_ties_and_vertical_segments(self):
        import numpy as np
        from sklearn.metrics import auc, roc_auc_score, roc_curve

        from platform_lab.charts import average_roc

        y = [0, 0, 1, 1, 0, 1]
        scores = [[0.2, 0.1, 0.9, 0.8, 0.8, 0.9], [0.4, 0.2, 0.4, 0.2, 0.2, 0.5]]
        x, t, sd = average_roc([roc_curve(y, p)[:2] for p in scores])
        self.assertAlmostEqual(
            auc(x, t), np.mean([roc_auc_score(y, p) for p in scores])
        )
        self.assertEqual((t[0], t[-1]), (0, 1))
        self.assertTrue((sd >= 0).all())

    def test_overflow(self):
        response = TestClient(app).post("/predict", json={"features": [1e30] * 6})
        self.assertEqual(response.status_code, 422)
