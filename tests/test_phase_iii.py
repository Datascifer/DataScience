"""Classical ML numerical, pipeline, model, and plotting tests.

Install requirements-ml.txt to exercise all optional booster, SHAP, and tuning tests.
"""
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from data.generate_phase_iii import generate,write_datasets,DATA_DIR
from machine_learning.common import (CLASSIFICATION,REGRESSION,features_target,split_data,make_cv)
from machine_learning.preprocessing.pipelines import model_pipeline
from machine_learning.supervised.classification import classifier_models
from machine_learning.supervised.regression import regressor_models,KernelMeanRegressor
from machine_learning.supervised.ensemble import native_catboost
from machine_learning.benchmarking.run import compare,workflow
from machine_learning.evaluation.metrics import classification_scores,regression_scores
from machine_learning.evaluation.plots import leaderboard_plot,classification_plots,regression_plots
from machine_learning.feature_engineering.run import compare_features
from machine_learning.evaluation.imbalance import compare_imbalance
from machine_learning.model_selection.tuning import tune,nested_scores
from machine_learning.explainability.run import explain

HAS_BOOST=all(importlib.util.find_spec(name) is not None for name in ("xgboost","lightgbm","catboost"))
HAS_IMBLEARN=importlib.util.find_spec("imblearn") is not None
HAS_OPTUNA=importlib.util.find_spec("optuna") is not None
HAS_SHAP=importlib.util.find_spec("shap") is not None


class PhaseIIIDataTests(unittest.TestCase):
    def test_deterministic_and_schema(self):
        frames=generate()
        self.assertEqual(set(frames),set([*CLASSIFICATION,*REGRESSION]))
        for name,frame in frames.items():
            pd.testing.assert_frame_equal(frame,generate()[name])
            committed=pd.read_csv(DATA_DIR/f"{name}.csv")
            self.assertEqual(list(frame.columns),list(committed.columns))
            self.assertEqual(frame.shape,committed.shape)
        with tempfile.TemporaryDirectory() as path:
            write_datasets(path,n=120)
            self.assertEqual(len(list(Path(path).glob("*.csv"))),11)
        with self.assertRaises(ValueError): generate(121)

    def test_specialized_fixtures(self):
        f=generate()
        self.assertEqual(f["multiclass"].target.nunique(),3)
        self.assertEqual(f["imbalanced"].target.sum(),24)
        self.assertTrue(f["mixed"].isna().any().any())
        self.assertTrue((f["count_features"].iloc[:,:-1]>=0).all().all())
        self.assertTrue((f["count_target"].target>=0).all())
        self.assertTrue((f["positive_target"].target>0).all())
        self.assertTrue((f["tweedie_target"].target==0).any())
        self.assertNotIn("is_outlier",features_target(f["regression"])[0].columns)

    def test_group_split_and_cross_validation(self):
        f=generate()["linear"]
        X,Xt,y,yt,groups=split_data(f,"classification",grouped=True)
        self.assertNotIn("group_id",X.columns)
        self.assertFalse(set(groups)&set(f.loc[Xt.index,"group_id"]))
        for tr,va in make_cv("classification",grouped=True).split(X,y,groups):
            self.assertFalse(set(groups.iloc[tr])&set(groups.iloc[va]))

    def test_preprocessing_fitted_on_train(self):
        f=generate()["mixed"]
        X,Xt,y,_,_=split_data(f,"classification")
        model=model_pipeline(LogisticRegression(max_iter=2000),"classification").fit(X,y)
        preprocess=model.named_steps["preprocess"]
        imputer=preprocess.named_transformers_["numeric"].named_steps["impute"]
        np.testing.assert_allclose(imputer.statistics_,X[["x1","x2"]].median().to_numpy())
        unknown=Xt.iloc[:2].copy()
        unknown["segment"]="never_seen_during_training"
        pred=model.predict_proba(unknown)
        self.assertEqual(pred.shape,(2,2))
        self.assertTrue(np.isfinite(pred).all())


class PhaseIIIModels(unittest.TestCase):
    def setUp(self):
        self.limit=threadpool_limits(limits=1)
        self.limit.__enter__()
        self.addCleanup(self.limit.__exit__,None,None,None)

    def test_classical_classifier_families(self):
        X,Xt,y,yt,_=split_data(generate(n=120)["nonlinear"],"classification")
        for name,estimator in classifier_models(boosters=False).items():
            with self.subTest(model=name):
                model=workflow(name,estimator,"classification").fit(X,y)
                p=np.asarray(model.predict(Xt)).ravel()
                scores=classification_scores(yt,p,model.predict_proba(Xt),model.classes_)
                self.assertTrue(0<=scores["f1_macro"]<=1)

    def test_classical_regressor_families(self):
        X,Xt,y,yt,_=split_data(generate(n=120)["regression"],"regression")
        for name,estimator in regressor_models(boosters=False).items():
            with self.subTest(model=name):
                model=workflow(name,estimator,"regression").fit(X,y)
                self.assertTrue(np.isfinite(regression_scores(yt,model.predict(Xt))["rmse"]))

    def test_count_models_and_glm_support(self):
        f=generate(n=120)
        X,Xt,y,yt,_=split_data(f["count_features"],"classification")
        for name in ("multinomial_nb","bernoulli_nb","complement_nb"):
            model=workflow(name,classifier_models("count_features",False)[name],"classification").fit(X,y)
            self.assertTrue(np.isfinite(model.predict_proba(Xt)).all())
        for scenario,name in [("count_target","poisson_glm"),("positive_target","gamma_glm"),("tweedie_target","tweedie_glm")]:
            X,Xt,y,_,_=split_data(f[scenario],"regression")
            model=workflow(name,regressor_models(scenario,False)[name],"regression").fit(X,y)
            self.assertTrue((model.predict(Xt)>0).all())

    @unittest.skipUnless(HAS_BOOST,"requires requirements-ml.txt boosters")
    def test_all_boosters_multiclass_regression_and_native_categories(self):
        frames=generate(n=120)
        for task,scenario,factory in [("classification","multiclass",classifier_models),("regression","regression",regressor_models)]:
            X,Xt,y,yt,_=split_data(frames[scenario],task)
            for name in ("xgboost","lightgbm","catboost"):
                with self.subTest(task=task,model=name):
                    model=workflow(name,factory(scenario)[name],task).fit(X,y)
                    pred=np.asarray(model.predict(Xt)).ravel()
                    self.assertEqual(pred.shape,(len(Xt),))
                    self.assertTrue(np.isfinite(pred).all())
                    if task=="classification":
                        self.assertTrue(np.isfinite(classification_scores(yt,pred,model.predict_proba(Xt),model.classes_)["roc_auc"]))
        X,Xt,y,_,_=split_data(frames["mixed"],"classification")
        _,pred=native_catboost(X,y,Xt)
        self.assertEqual(len(pred),len(Xt))

    def test_cv_selection_and_model_roundtrip(self):
        f=generate(n=120)["linear"]
        board,summary,model,Xt,yt=compare(f,"classification","linear",
            models=["dummy","logistic"],boosters=False,grouped=True)
        self.assertEqual(summary["model"],board.model.iloc[0])
        self.assertTrue(board.cv_mean.is_monotonic_decreasing)
        for key in ("fit_cpu_seconds","predict_cpu_seconds","peak_python_fit_bytes","serialized_model_bytes"):
            self.assertGreaterEqual(summary[key],0)
        buffer=io.BytesIO();joblib.dump(model,buffer);buffer.seek(0)
        np.testing.assert_array_equal(model.predict(Xt),joblib.load(buffer).predict(Xt))

    def test_kernel_mean_predictions(self):
        model=KernelMeanRegressor(.2).fit([[0],[1],[2]],[0,1,2])
        np.testing.assert_allclose(model.predict([[0],[1],[2]]),[0,1,2],atol=1e-4)
        with self.assertRaises(ValueError):KernelMeanRegressor(0).fit([[0],[1]],[0,1])

    def test_feature_engineering(self):
        result=compare_features(generate(n=120)["high_dimensional"])
        self.assertEqual(set(result.strategy),{"baseline","interactions","univariate","l1","rfe"})
        self.assertEqual(result.set_index("strategy").loc["rfe","features_after_selection"],5)
        self.assertTrue(np.isfinite(result.cv_mean).all())

    @unittest.skipUnless(HAS_IMBLEARN,"requires imbalanced-learn")
    def test_imbalance_and_calibration(self):
        methods,calibration,results,_,_,_=compare_imbalance(generate()["imbalanced"])
        self.assertEqual(len(methods),4)
        self.assertEqual(len(calibration),2)
        self.assertEqual(len(results),2)
        self.assertTrue(results.threshold.between(0,1).all())
        self.assertTrue(results.average_precision.between(0,1).all())

    def test_tuning_and_nested_cv(self):
        X,_,y,_,_=split_data(generate(n=120)["linear"],"classification")
        for method in ("grid","random"):
            _,score,C=tune(X,y,method,trials=2)
            self.assertTrue(0<=score<=1)
            self.assertGreater(C,0)
        self.assertEqual(len(nested_scores(X,y)),3)

    @unittest.skipUnless(HAS_OPTUNA,"requires optuna")
    def test_optuna(self):
        X,_,y,_,_=split_data(generate(n=120)["linear"],"classification")
        m,s,c=tune(X,y,"optuna",trials=2)
        self.assertTrue(0<=s<=1)
        self.assertGreater(c,0)
        self.assertEqual(m.predict(X).shape,(len(X),))

    def test_benchmark_visualizations(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            board,summary,model,X,y=compare(generate(n=120)["nonlinear"],"classification","nonlinear",["logistic","decision_tree"],False)
            leaderboard_plot(board,"classification",out)
            classification_plots(y,model,X,out)
            board,summary,model,X,y=compare(generate(n=120)["regression"],"regression","regression",["ridge","decision_tree"],False)
            regression_plots(y,model.predict(X),out)
            self.assertEqual(len(list(out.iterdir())),6)
            self.assertTrue(all(p.stat().st_size>1000 for p in out.iterdir()))

    @unittest.skipUnless(HAS_SHAP,"requires shap")
    def test_shap_and_permutation(self):
        with tempfile.TemporaryDirectory() as temp:
            table,expl=explain(generate(n=120)["regression"],Path(temp))
            self.assertEqual(len(table),4)
            self.assertEqual(expl.values.shape,(30,4))
            self.assertEqual(len(list(Path(temp).iterdir())),5)


if __name__=="__main__":
    unittest.main()
