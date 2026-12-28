import sqlite3
import tempfile
import unittest

import numpy as np
import torch as t

from deep_learning.data import fixtures
from deep_learning.lab import run
from deep_learning.models import Graph, Language, Sequence
from deep_learning.train import run as train
from deep_learning.train import split


class NeuralTests(unittest.TestCase):
    def test_architectures(self):
        scores = run()
        self.assertEqual(scores.model.nunique(), 29)
        self.assertTrue(np.isfinite(scores.loss).all())
        self.assertTrue((scores.parameters > 0).all())

    def test_data(self):
        d = fixtures()
        for key, v in fixtures().items():
            self.assertTrue(t.equal(d[key], v))
        self.assertFalse(t.equal(d["images"], fixtures(5)["images"]))
        self.assertTrue(t.equal(d["edges"], d["edges"].T))
        with self.assertRaises(ValueError):
            fixtures(size=5)

    def test_causality(self):
        d = fixtures(n=12)
        for model, x in [
            (Language("decoder"), d["tokens"]),
            (Sequence("tcn"), d["sequence"]),
        ]:
            model.eval()
            altered = x.clone()
            altered[:, 6:] = 0
            t.testing.assert_close(model(x)[:, :6], model(altered)[:, :6])

    def test_graph_permutation(self):
        d = fixtures(n=12)
        x, a = d["nodes"], d["edges"]
        idx = t.randperm(12)
        for k in ["gcn", "gat", "sage"]:
            g = Graph(k)
            t.testing.assert_close(g(x, a)[idx], g(x[idx], a[idx][:, idx]))

    def test_restore(self):
        _, _, tr, va, te = split(42)
        self.assertEqual(len(set(tr) | set(va) | set(te)), 512)
        with tempfile.TemporaryDirectory() as path:
            _m, _data, history, p = train(out=path, epochs=3)
            self.assertTrue(np.isfinite(p).all())
            with sqlite3.connect(path + "/runs.db") as db:
                self.assertAlmostEqual(
                    db.execute("select validation_loss from runs").fetchone()[0],
                    min(v for _, v in history),
                )

    def test_link_holdout(self):
        from deep_learning.data import link_split

        edges = fixtures()["edges"]
        train, pairs, truth = link_split(edges)
        i, j = pairs.T
        self.assertFalse(train[i, j].any() or train[j, i].any())
        t.testing.assert_close(edges[i, j].float(), truth)
