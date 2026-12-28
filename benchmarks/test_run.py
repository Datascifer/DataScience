import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.run import run, validate
from deep_learning.models import dense


class BenchmarkTests(unittest.TestCase):
    def test_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = run(folder, batches=[4], warmup=1, repeats=3)
            self.assertEqual(len(rows), 6)
            with (Path(folder) / "samples.csv").open() as f:
                samples = list(csv.DictReader(f))
            self.assertEqual(len(samples), 18)
            for row in rows:
                self.assertGreaterEqual(row["p95_ms"], row["median_ms"])
                self.assertGreater(row["items_per_s"], 0)
                self.assertIsNone(row["peak_allocated_bytes"])
                self.assertEqual(row["max_abs_error"], 0)
            self.assertIsNone(
                json.loads((Path(folder) / "environment.json").read_text())["gpu"]
            )

    def test_invalid(self):
        for kwargs in [
            {"batches": []},
            {"batches": [2, 2]},
            {"batches": [0]},
            {"warmup": 0},
            {"repeats": 1},
            {"device": "auto"},
        ]:
            with self.assertRaises(ValueError):
                run(None, **kwargs)

    @patch("torch.cuda.is_available", return_value=False)
    def test_no_silent_fallback(self, _):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            run(None, "cuda")

    def test_nonfinite(self):
        with self.assertRaises(ArithmeticError):
            validate(
                dense(8, 2),
                torch.full((3, 8), float("nan")),
                torch.zeros(3, dtype=torch.long),
                "cpu",
            )
