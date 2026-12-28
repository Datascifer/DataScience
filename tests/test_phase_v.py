"""Temporal integrity, seeded fixtures, forecast model families, metrics, SQL and plots."""
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from data.generate_phase_v import Config,generate,write_datasets,DATA_DIR,SCENARIOS
from time_series.common import validate,load_data,expanding_splits
from time_series.forecasting.models import predict,BASE_MODELS,MODELS
from time_series.forecasting.backtest import backtest,evaluate
from time_series.forecasting.metrics import metrics
from time_series.anomalies.detect import detect,causal_features
from time_series.anomalies.change_points import detect as changes,match_events
from time_series.volatility.backtest import backtest as volatility
from time_series.diagnostics.run import diagnostics
from time_series.visualization.plots import forecast_plots,anomaly_plots,change_plots,volatility_plots,diagnostic_plots
from sql.dialects.run import verify,statements,DIALECTS


class PhaseVData(unittest.TestCase):
    def test_seeded_data_and_committed_fixtures(self):
        data=generate();self.assertEqual(tuple(data),SCENARIOS)
        for name,frame in data.items():
            pd.testing.assert_frame_equal(frame,generate()[name])
            committed=pd.read_csv(DATA_DIR/f"{name}.csv")
            pd.testing.assert_frame_equal(committed,frame,check_dtype=False,rtol=1e-7,atol=1e-8)
            self.assertEqual(len(validate(frame)),240)
        self.assertEqual(data["regime"].change_point.sum(),2)
        self.assertEqual(data["anomalies"].anomaly_event.sum(),9)
        self.assertTrue((data["volatility"].true_variance>0).all())
        self.assertFalse(generate(Config(seed=90))["autoregressive"].equals(data["autoregressive"]))
        with tempfile.TemporaryDirectory() as p:
            write_datasets(p,Config(n=120,seed=123,period=12))
            self.assertEqual(len(list(Path(p).glob("*.csv"))),8)
            self.assertTrue((Path(p)/"generation_config.json").exists())
        with self.assertRaises(ValueError):generate(Config(autocorrelation=1.1))

    def test_schema_rejects_time_and_feature_leakage_errors(self):
        f=generate()["trend_seasonal"]
        bad=[f.iloc[::-1],f.drop(index=40),f.assign(timestamp=f.timestamp.iloc[0]),f.assign(target=np.nan),
             f.assign(future_target=0)]
        for a in bad:
            with self.assertRaises(ValueError):validate(a)

    def test_expanding_and_rolling_gap(self):
        for window in (None,60):
            splits=list(expanding_splits(180,14,3,2,window))
            self.assertEqual(len(splits),3)
            for tr,va in splits:
                self.assertEqual(va.start-tr.stop,2)
                self.assertEqual(va.stop-va.start,14)
                if window:self.assertEqual(tr.stop-tr.start,window)
            self.assertEqual(splits[-1][1].stop,180)

    def test_metrics(self):
        m=metrics([1.,3.],[2.,3.],[0.,1.,2.,3.],1,[0.,2.],[3.,4.])
        self.assertAlmostEqual(m["mae"],.5);self.assertAlmostEqual(m["rmse"],math.sqrt(.5))
        self.assertAlmostEqual(m["mase"],.5);self.assertEqual(m["interval_coverage"],1)
        self.assertTrue(np.isnan(metrics([0.],[0.],[1.,1.],1)["mase"]))
        self.assertEqual(metrics([0.],[0.],[1.,2.],1)["smape_percent"],0)
        with self.assertRaises(ValueError):metrics([1.],[1.],[1.,2.],1,[2.],[1.])


class PhaseVModels(unittest.TestCase):
    def setUp(self):
        self.limit=threadpool_limits(limits=1);self.limit.__enter__()
        self.addCleanup(self.limit.__exit__,None,None,None)

    def test_every_base_forecast(self):
        frame=load_data("trend_seasonal").iloc[:150]
        for name in BASE_MODELS:
            with self.subTest(model=name):
                p=predict(name,frame,9)
                self.assertEqual(p.mean.shape,(9,));self.assertTrue(np.isfinite(p.mean).all())
        np.testing.assert_array_equal(predict("seasonal_naive",frame,9).mean,np.resize(frame.target.iloc[-7:],9))

    @unittest.skipUnless(importlib.util.find_spec("xgboost"),"install requirements-ml.txt for XGBoost")
    def test_xgboost_recursive(self):
        f=load_data("autoregressive").iloc[:150]
        self.assertTrue(np.isfinite(predict("xgboost_lags",f,9).mean).all())

    def test_sarimax_var_and_future_exogenous_contract(self):
        f=load_data("exogenous");tr=f.iloc[:150]
        with self.assertRaises(ValueError):predict("sarimax",tr,10)
        p=predict("sarimax",tr,10,future_x=f.x_known.iloc[150:160])
        self.assertEqual(p.mean.shape,(10,));self.assertTrue(np.isfinite(p.lower).all())
        varied=predict("sarimax",tr,10,future_x=f.x_known.iloc[150:160]+2)
        self.assertGreater(np.abs(p.mean-varied.mean).mean(),.01)
        q=predict("var",load_data("multivariate").iloc[:150],10)
        self.assertEqual(q.mean.shape,(10,));self.assertTrue(np.isfinite(q.upper).all())

    def test_true_holdout_and_gap_no_leakage(self):
        f=load_data("trend_seasonal")
        args=dict(models=["naive","seasonal_naive","ridge_lags"],period=7,horizon=14,folds=3,gap=3,window=100)
        board,folds,cv,summary,holdout=backtest(f,**args)
        changed=f.copy();changed.loc[len(f)-17:,"target"]+=100
        b2,_,c2,s2,h2=backtest(changed,**args)
        self.assertEqual(summary.model.iloc[0],s2.model.iloc[0])
        np.testing.assert_allclose(holdout.prediction,h2.prediction)
        np.testing.assert_allclose(cv.prediction,c2.prediction)
        self.assertTrue((folds.origin<folds.validation_start).all())
        self.assertEqual(holdout.lead.iloc[0],4)
        self.assertEqual(holdout.timestamp.iloc[-1],f.timestamp.iloc[-1])
        self.assertTrue((cv.timestamp<holdout.timestamp.min()).all())
        self.assertTrue((cv.timestamp-cv.origin==pd.to_timedelta(cv.lead,unit="D")).all())

    def test_multivariate_future_companion_not_used(self):
        f=load_data("multivariate")
        a,p=evaluate("var",f,slice(0,150),slice(153,163))
        changed=f.copy();changed.loc[150:,"companion"]+=999
        _,q=evaluate("var",changed,slice(0,150),slice(153,163))
        np.testing.assert_allclose(p.prediction,q.prediction)

    def test_anomaly_causal_and_reference_exclusion(self):
        f=load_data("anomalies");board,points,cutoff=detect(f)
        self.assertEqual(set(board.model),{"seasonal_residual","isolation_forest","local_outlier_factor"})
        self.assertTrue(board.f1.between(0,1).all())
        changed=f.copy();changed.anomaly_event=1-changed.anomaly_event
        _,p2,_=detect(changed)
        np.testing.assert_allclose(points.anomaly_score,p2.anomaly_score)
        changed=f.copy();changed.loc[cutoff+4:,"target"]+=500
        a=causal_features(f.target);b=causal_features(changed.target)
        pd.testing.assert_frame_equal(a.iloc[:cutoff+4],b.iloc[:cutoff+4])

    def test_change_points_and_matching(self):
        board,points=changes(load_data("regime"))
        self.assertEqual(set(board.model),{"pelt","binary_segmentation"})
        self.assertTrue(board.matches.between(0,2).all())
        self.assertTrue((points["index"]<240).all())
        self.assertEqual(match_events([10,20],[8,11,21],3)["matches"],2)

    def test_volatility_one_step_no_future_or_truth_leakage(self):
        f=load_data("volatility")
        summary,p=volatility(f,origins=5)
        self.assertEqual(len(p),15)
        self.assertTrue((p.variance>0).all())
        self.assertTrue((p.timestamp-p.origin==pd.Timedelta(days=1)).all())
        f.loc[len(f)-1,"target"]+=999;f.true_variance*=4
        _,q=volatility(f,origins=5)
        np.testing.assert_allclose(p.variance,q.variance)
        self.assertTrue(np.isfinite(summary.mean_qlike).all())

    def test_stationarity_stl(self):
        f=load_data("trend_seasonal");tests,components=diagnostics(f)
        self.assertEqual(set(tests.test),{"ADF","KPSS"})
        np.testing.assert_allclose(components.observed,components.trend+components.seasonal+components.residual)

    def test_plots(self):
        f=load_data("trend_seasonal")
        with tempfile.TemporaryDirectory() as p:
            p=Path(p)
            board,folds,cv,summary,holdout=backtest(f,["naive","seasonal_naive"],folds=2)
            forecast_plots(f,board,folds,cv,holdout,p)
            _,components=diagnostics(f);diagnostic_plots(f,components,p)
            a=load_data("anomalies");_,points,cutoff=detect(a);anomaly_plots(a,points,cutoff,p)
            a=load_data("regime");_,points=changes(a);change_plots(a,points,p)
            a=load_data("volatility");_,points=volatility(a,origins=4);volatility_plots(a,points,p)
            self.assertEqual(len(list(p.glob("*.png"))),8)
            self.assertEqual(len(list(p.glob("*.html"))),3)
            self.assertTrue(all(path.stat().st_size>1000 for path in p.iterdir()))


class PhaseVSQL(unittest.TestCase):
    def test_dialect_translations_and_native_duckdb(self):
        self.assertTrue(all(len(statements(d))==6 for d in DIALECTS))
        status,results=verify(load_data("trend_seasonal"))
        self.assertEqual(len(status),18);self.assertTrue((status.status=="pass").all())
        self.assertEqual(len(results["rolling_window"]),240)
        self.assertEqual(results["monthly_summary"].n.sum(),240)
        self.assertEqual(len(results["top_3_by_month"]),24)
        self.assertEqual(results["rolling_window"].previous_target.isna().sum(),1)

    @unittest.skipUnless(os.getenv("TEST_POSTGRES_DSN"),"native PostgreSQL requires isolated test DSN; CI provides one")
    def test_native_postgresql(self):
        status,_=verify(load_data("trend_seasonal"),os.environ["TEST_POSTGRES_DSN"])
        self.assertEqual((status["mode"]=="native_postgres").sum(),6)


if __name__=="__main__":unittest.main()
