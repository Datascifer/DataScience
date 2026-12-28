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
