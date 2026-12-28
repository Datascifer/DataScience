import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from research.run import run
from research.xvii_agents import Agent, approve_export


class Research(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path("outputs/research-ci")
        cls.m = list(run(out=cls.out).values())

    def test_xi(self):
        m = self.m[0]
        self.assertLess(m["fourier_mse"], m["identity_mse"])
        self.assertLess(m["pinn_mae"], 0.05)
        self.assertEqual(m["symbolic_power"], 1)
        self.assertAlmostEqual(m["rate"], 1, places=4)

    def test_xii(self):
        self.assertTrue(0 <= self.m[1]["tpr_gap"] <= 1)
        self.assertIn(
            "limitation",
            json.loads((self.out / "xii_governance/model_card.json").read_text()),
        )

    def test_xiii(self):
        self.assertGreater(self.m[2]["mask_iou"], 0.7)
        self.assertIn("contrast_0", self.m[2])

    def test_xiv(self):
        self.assertEqual(set(self.m[3]), {"gcn", "gat", "sage"})
        self.assertTrue(all(0 <= a <= 1 for a in self.m[3].values()))

    def test_xv(self):
        self.assertGreater(self.m[4]["retrieval"], 0.5)
        self.assertTrue(np.isfinite(list(self.m[4].values())).all())

    def test_xvi(self):
        d = torch.load(self.out / "xvi_world/motion.pt", weights_only=True)[
            "frames"
        ].flatten(1)
        self.assertFalse((d[:192, None] == d[None, 192:]).all(-1).any())
        self.assertGreater(self.m[5]["latent_sd"], 0.01)

    def test_xvii(self):
        a = Agent([1, 2], ["mean"])
        for tool, n in [("max", 1), ("mean", True), ("mean", 3)]:
            with self.assertRaises(PermissionError):
                a.call(tool, n)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.json"
            self.assertFalse(approve_export(a, path, lambda _: "no"))
            self.assertFalse(path.exists())
            self.assertTrue(approve_export(a, path, lambda _: "APPROVE"))

    def test_xviii(self):
        self.assertAlmostEqual(self.m[7]["weight_sum"], 1, places=5)
        self.assertGreaterEqual(self.m[7]["es95"], self.m[7]["var95"])

    def test_xix(self):
        self.assertLess(self.m[8]["marginal_error"], 1e-8)
        self.assertGreaterEqual(self.m[8]["gram_min_eigenvalue"], -1e-8)

    def test_xx(self):
        self.assertGreater(self.m[9]["low"], 0.0)
        for path, expected in json.loads((self.out / "manifest.json").read_text())[
            "sha256"
        ].items():
            self.assertEqual(
                hashlib.sha256((self.out / path).read_bytes()).hexdigest(), expected
            )
