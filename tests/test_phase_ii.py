"""Numerical and plotting regression tests for Phase II."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import stats

from data.generate_phase_ii import DATA_DIR, generate, write_datasets
from probability.distributions import python_templates as distributions
from probability.sampling import python_templates as sampling
from probability.multivariate import python_templates as multivariate
from statistical_analysis.descriptive import python_templates as descriptive
from statistical_analysis.inference import python_templates as inference
from statistical_analysis.diagnostics import python_templates as diagnostics
from statistical_analysis.power import python_templates as power


class PhaseIIDataTests(unittest.TestCase):
    def test_fixed_seed_and_committed_data(self):
        frames = generate()
        self.assertEqual(len(frames),4)
        with tempfile.TemporaryDirectory() as temp:
            write_datasets(temp)
            for name,frame in frames.items():
                pd.testing.assert_frame_equal(frame,generate()[name])
                self.assertEqual(len(frame),180)
                pd.testing.assert_frame_equal(pd.read_csv(Path(temp)/f"{name}.csv"),
                    pd.read_csv(DATA_DIR/f"{name}.csv"),check_exact=False,rtol=1e-7,atol=1e-7)

    def test_sample_size_validation(self):
        for size in (30,91):
            with self.assertRaises(ValueError):
                generate(n=size)

    def test_probability_laws(self):
        df = generate()["distributions"]
        self.assertEqual(set(df.columns),set(distributions.definitions()))
        for col,(law,discrete) in distributions.definitions().items():
            domain = distributions.plot_domain(law,discrete)
            self.assertTrue(np.all(np.diff(law.cdf(domain)) >= 0))
            q = law.ppf(.5)
            self.assertGreaterEqual(law.cdf(q)+1e-12,.5)
            if discrete:
                self.assertTrue(np.all(df[col]%1==0))
        summary = distributions.theoretical_summary(df)
        self.assertEqual(len(summary),11)
        self.assertAlmostEqual(summary.set_index("distribution").loc["poisson","theoretical_mean"],3)

    def test_clt_standardized_mean(self):
        draws = sampling.simulate_clt()
        self.assertTrue(abs(draws[100].mean()) < .1)
        self.assertTrue(abs(draws[100].std()-1)<.1)
        self.assertLess(abs(stats.skew(draws[100])),abs(stats.skew(draws[1])))

    def test_bootstrap_and_monte_carlo(self):
        x = generate()["distributions"].exponential.to_numpy()
        draws,ci = sampling.bootstrap_mean(x)
        np.testing.assert_array_equal(draws,sampling.bootstrap_mean(x)[0])
        self.assertLess(ci[0],x.mean())
        self.assertGreater(ci[1],x.mean())
        _,_,pi,se = sampling.estimate_pi()
        self.assertLess(abs(pi-np.pi),4*se)
        with self.assertRaises(ValueError):
            sampling.bootstrap_mean([1,np.nan])

    def test_known_gaussian_conditional(self):
        mean,sd = multivariate.conditional_y_given_x([1,3])
        np.testing.assert_allclose(mean,[2,3.2])
        self.assertAlmostEqual(sd,1.6)

    def test_descriptive_stats(self):
        df = generate()["joint_gaussian"]
        result = descriptive.descriptive_summary(df)
        self.assertEqual(list(result.index),["x","y","z"])
        np.testing.assert_allclose(result.sample_sd**2,result.sample_variance)
        self.assertTrue((result.n==180).all())

    def test_confidence_intervals(self):
        df = generate()["inference"]
        a = df[df.group=="A"].measurement.to_numpy()
        b = df[df.group=="B"].measurement.to_numpy()
        np.testing.assert_allclose(inference.mean_ci(a),stats.ttest_1samp(a,0).confidence_interval())
        np.testing.assert_allclose(inference.welch_ci(a,b),
                                   stats.ttest_ind(a,b,equal_var=False).confidence_interval())

    def test_hypothesis_tests_and_multiplicity(self):
        results,pairs,checks = inference.analyze(generate()["inference"])
        self.assertEqual(len(results),7)
        self.assertTrue(results.p_value.between(0,1).all())
        self.assertTrue((pairs.p_holm >= pairs.p_value).all())
        self.assertTrue(pairs.p_holm.between(0,1).all())
        self.assertEqual(len(pairs),3)
        self.assertEqual(len(checks),6)
        paired = results.set_index("test").loc["paired_t_after_minus_before"]
        self.assertGreater(paired.ci_lower,0)
        self.assertEqual(paired.ci_estimand,"raw paired mean change")

    def test_diagnostics(self):
        df = generate()["diagnostics"]
        vals = diagnostics.qq_pp(df.normal,stats.norm())
        self.assertTrue(all(np.all(np.diff(v)>=0) for v in vals))
        self.assertTrue(np.all((vals[2]>0)&(vals[2]<1)))
        results = diagnostics.compare_positive_sample(df.right_skew)
        self.assertEqual(len(results),4)
        self.assertTrue(np.isfinite(results.aic).all())
        self.assertEqual(results.delta_aic.min(),0)
        self.assertTrue(results.aic.is_monotonic_increasing)
        with self.assertRaises(ValueError):
            diagnostics.compare_positive_sample([0,1,2])

    def test_power_calculation(self):
        sizes=[]
        for d in (.2,.5,.8):
            n,achieved = power.sample_size(d)
            sizes.append(n)
            self.assertGreaterEqual(achieved,.8)
        self.assertGreater(sizes[0],sizes[1])
        self.assertGreater(sizes[1],sizes[2])
        curves = power.power_curves()
        for _, group in curves.groupby("effect_size"):
            self.assertTrue(np.isfinite(group.power).all())
            self.assertTrue((np.diff(group.power) >= -1e-10).all())
        with self.assertRaises(ValueError):
            power.sample_size(0)


class PhaseIIPlotTests(unittest.TestCase):
    def test_probability_plots(self):
        frames=generate()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            for module,name in [(distributions,"distributions"),(multivariate,"joint_gaussian")]:
                for func in (module.matplotlib_plots,module.seaborn_plots,module.plotly_plots):
                    func(frames[name],p)
            self.assertEqual(len(list(p.iterdir())),6)
            self.assertTrue(all(f.stat().st_size>1000 for f in p.iterdir()))

    def test_other_analysis_plots(self):
        frames=generate()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            draws,interval=sampling.bootstrap_mean(frames["distributions"].exponential)
            points,inside,_,_=sampling.estimate_pi()
            sampling.render(sampling.simulate_clt(),draws,interval,points,inside,p)
            descriptive.render(frames["joint_gaussian"],p)
            inference.render(frames["inference"],p)
            diagnostics.render(frames["diagnostics"],p)
            power.render(power.power_curves(),p)
            self.assertEqual(len(list(p.iterdir())),6)
            self.assertTrue(all(f.stat().st_size>1000 for f in p.iterdir()))


if __name__=="__main__":
    unittest.main()
