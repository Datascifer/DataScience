import csv
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from generate import generate

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def test_fixture(self):
        with (ROOT / "solar.csv").open() as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(rows, [list(map(str, row)) for row in generate()])
        self.assertEqual(len(rows), 720)
        self.assertNotEqual(list(generate(1)), list(generate(2)))

    def test_energy_and_value(self):
        for _, _, output, used, sold, value in generate():
            self.assertEqual(output, used + sold)
            self.assertGreaterEqual(sold, 0)
            self.assertEqual(value, used * 18 + sold * 7)

    def test_dashboard(self):
        app = AppTest.from_file(str(ROOT / "python/app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [m.value for m in app.metric],
            ["171,339 kWh", "102,873 kWh", "68,466 kWh", "$23,310"],
        )
        app.selectbox[0].select("Harbor")
        app.radio[0].set_value(7)
        app.selectbox[1].set_value("cents")
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [m.value for m in app.metric],
            ["15,021 kWh", "9,482 kWh", "5,539 kWh", "$2,094"],
        )
        self.assertEqual(len(app.dataframe[0].value), 7)
