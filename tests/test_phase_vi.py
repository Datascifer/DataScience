import unittest

from advanced_statistics.study import analyze, experiment, generate


class Inference(unittest.TestCase):
    def test_effects(self):
        for effect in [2.0, 0.0]:
            for k, v in analyze(generate(effect=effect)).items():
                self.assertAlmostEqual(
                    v, 0.5 if k == "cox_log_hr" else effect, delta=0.15, msg=k
                )

    def test_power(self):
        n, p = experiment()
        self.assertEqual(n, 100)
        self.assertTrue(0.74 < p < 0.86)

    def test_seed(self):
        self.assertTrue(generate().equals(generate()))
        self.assertFalse(generate().equals(generate(seed=2)))
        with self.assertRaises(ValueError):
            generate(0)
