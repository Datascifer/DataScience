"""Ground-truth exclusion, model execution, metrics, reproducibility and SQL tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from data.generate_phase_iv import generate,write_datasets,DATA_DIR,SCENARIOS
from data.generate_complex import Config,generate as generate_complex,write_dataset
from unsupervised_learning.common import features,prepare
from unsupervised_learning.clustering.models import MODEL_NAMES
from unsupervised_learning.clustering.run import compare as cluster
from unsupervised_learning.evaluation.metrics import scores
from unsupervised_learning.evaluation.stability import stability,sensitivity
from unsupervised_learning.dimensionality_reduction.models import METHODS
from unsupervised_learning.dimensionality_reduction.run import compare as embed,preservation
from unsupervised_learning.visualization.plots import cluster_plots,embedding_plots,sensitivity_plot
from sql.run_shortcuts import run as sql_run,statements

HAS_UMAP=importlib.util.find_spec("umap") is not None


class PhaseIVData(unittest.TestCase):
    def test_deterministic_committed_data_and_schema(self):
        frames=generate();self.assertEqual(tuple(frames),SCENARIOS)
        for name,frame in frames.items():
            with self.subTest(scenario=name):
                pd.testing.assert_frame_equal(frame,generate()[name])
                loaded=pd.read_csv(DATA_DIR/f"{name}.csv")
                pd.testing.assert_frame_equal(loaded,frame,check_dtype=False,rtol=1e-7,atol=1e-8)
                self.assertEqual(len(frame),240)
                self.assertTrue(all(c.startswith("x") for c in features(frame)))
        self.assertEqual((frames["background_noise"].reference_label==-1).sum(),40)
        self.assertTrue((features(frames["nonnegative_counts"])>=0).all().all())
        self.assertNotIn("reference_label",frames["swiss_roll"])
        self.assertNotIn("reference_label",frames["null"])
        self.assertIn("latent_coordinate",frames["swiss_roll"])
        with tempfile.TemporaryDirectory() as directory:
            write_datasets(directory,n=120,seed=123)
            self.assertEqual(len(list(Path(directory).glob("*.csv"))),10)
        with self.assertRaises(ValueError):generate(n=121)

    def test_schema_rejects_unknown_labels_nonfinite_and_duplicate_ids(self):
        f=generate(n=120)["moons"]
        for bad in (f.assign(target=1),f.assign(x1=np.inf),f.assign(row_id=1),f.assign(x1="category")):
            with self.assertRaises(ValueError):features(bad)
        a=prepare(features(f.assign(x1=f.x1.mask(f.index==0))))
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):prepare(features(f),nonnegative=True)

    def test_complex_generator_parameterized(self):
        config=Config(n=240,features=8,seed=12,correlation=.75,interaction=2,missing_rate=.05,outlier_rate=.1)
        a=generate_complex(config)
        pd.testing.assert_frame_equal(a,generate_complex(config))
        self.assertEqual(a.shape,(240,11))
        self.assertEqual(a.is_outlier.sum(),24)
        self.assertEqual(a.iloc[:,:8].isna().sum().sum(),96)
        self.assertFalse(a.equals(generate_complex(Config(**{**config.__dict__,"seed":13}))))
        self.assertEqual(a.target.isna().sum(),0)
        with tempfile.TemporaryDirectory() as directory:
            write_dataset(directory,config)
            self.assertTrue((Path(directory)/"generation_config.json").exists())
        with self.assertRaises(ValueError):generate_complex(Config(correlation=1))

    def test_sql_shortcuts_results(self):
        with tempfile.TemporaryDirectory() as directory:
            res=sql_run(directory,seed=44,n=120)
            self.assertEqual(len(res),13)
            self.assertEqual(set(res),set(statements()))
            self.assertEqual(res["null_audit"].rows_total.iloc[0],120)
            self.assertEqual(res["left_join_missing"].query("segment == 'unmatched'").matched_rows.iloc[0],0)
            self.assertEqual(len(res["rank_within_group"]),120)
            self.assertTrue((res["rank_within_group"].groupby("group_id").row_number.min()==1).all())
            self.assertEqual(res["running_and_lag"].previous_row_target.isna().sum(),20)
            self.assertIn("idx_observation_group_row"," ".join(res["explain_index"].detail))
            self.assertEqual(len(list(Path(directory).glob("*.csv"))),13)


class PhaseIVModels(unittest.TestCase):
    def setUp(self):
        self.limit=threadpool_limits(limits=1);self.limit.__enter__()
        self.addCleanup(self.limit.__exit__,None,None,None)

    def test_every_clustering_estimator(self):
        f=generate(n=120)["spherical"]
        board,labels,profiles,confidence,a=cluster(f)
        self.assertEqual(tuple(board.model),MODEL_NAMES)
        self.assertTrue(board.coverage.between(0,1).all())
        self.assertTrue(all(len(z)==len(f) for z in labels.values()))
        self.assertEqual(set(confidence.model),{"gaussian_mixture","bayesian_gaussian_mixture"})
        self.assertTrue(confidence.max_component_probability.between(0,1).all())
        self.assertEqual(profiles.groupby("model").rows.sum().unique().tolist(),[120])
        self.assertGreater(board.set_index("model").loc["kmeans","ari_all"],.95)

    def test_scenarios_and_reference_exclusion(self):
        for name,f in generate(n=120).items():
            with self.subTest(scenario=name):
                board,z,_,_,a=cluster(f,["kmeans","hdbscan"],2)
                self.assertEqual(len(z["kmeans"]),120)
                if "reference_label" in f:
                    scrambled=f.assign(reference_label=np.roll(f.reference_label,5))
                    _,other,_,_,_=cluster(scrambled,["kmeans"],2)
                    np.testing.assert_array_equal(other["kmeans"],z["kmeans"])
                else:
                    self.assertTrue(board.ari_all.isna().all())

    def test_metric_noise_and_degenerate_cases(self):
        f=generate(n=120)["background_noise"]
        a=prepare(features(f));truth=f.reference_label.to_numpy()
        result=scores(a,truth,truth)
        self.assertAlmostEqual(result["ari_all"],1)
        self.assertAlmostEqual(result["reference_noise_recall"],1)
        self.assertAlmostEqual(result["coverage"],5/6)
        all_noise=scores(a,np.full(len(f),-1),truth)
        self.assertEqual(all_noise["n_clusters"],0)
        self.assertTrue(np.isnan(all_noise["silhouette"]))
        self.assertEqual(all_noise["reference_inlier_coverage"],0)
        self.assertTrue(np.isnan(scores(a,np.zeros(len(f),dtype=int))["davies_bouldin"]))

    def test_stability_and_sensitivity(self):
        X=features(generate(n=120)["varying_density"])
        pairs=stability(X,["kmeans","hdbscan"],repeats=3)
        self.assertEqual(len(pairs),6)
        self.assertTrue((pairs.overlap>0).all())
        self.assertTrue(pairs.joint_coverage.between(0,1).all())
        sweep=sensitivity(X)
        self.assertEqual(len(sweep),25)
        self.assertTrue(sweep.coverage.between(0,1).all())
        self.assertEqual(sweep.gmm_bic.notna().sum(),5)

    def test_reducers_except_umap(self):
        f=generate(n=120)["nonnegative_counts"]
        table,z,weights=embed(f,include_umap=False)
        self.assertEqual(set(table.method),set(METHODS)-{"umap"})
        self.assertTrue(table.trustworthiness.between(0,1).all())
        self.assertTrue(table.knn_overlap.between(0,1).all())
        self.assertTrue((table.knn15_graph_components>=1).all())
        self.assertTrue(table.distinct_coordinates_6dp.between(1,120).all())
        self.assertTrue(all(x.shape==(120,2) and np.isfinite(x).all() for x in z.values()))
        self.assertTrue((z["nmf"]>=0).all())
        self.assertEqual(set(weights.method),{"pca","truncated_svd","ica","nmf"})
        with self.assertRaises(ValueError):embed(generate(n=120)["moons"],["nmf"])

    @unittest.skipUnless(HAS_UMAP,"install requirements-unsupervised.txt")
    def test_umap_and_continuous_manifold(self):
        f=generate(n=120)["swiss_roll"]
        table,z,_=embed(f,["umap","isomap"])
        self.assertTrue(table.trustworthiness.between(0,1).all())
        self.assertIn("umap",z)
        # A continuous metadata perturbation must not alter fitting.
        _,other,_=embed(f.assign(latent_coordinate=-f.latent_coordinate),["isomap"])
        np.testing.assert_allclose(np.abs(z["isomap"]),np.abs(other["isomap"]))

    def test_preservation_identity(self):
        a=prepare(features(generate(n=120)["moons"]))
        result=preservation(a,a)
        for score in result.values():self.assertAlmostEqual(score,1)

    def test_plots_and_html(self):
        f=generate(n=120)["high_dimensional"]
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            board,z,_,_,a=cluster(f,["kmeans","hdbscan"])
            cluster_plots(a,f,z,board,out)
            board,embeddings,_=embed(f,["pca","ica"])
            embedding_plots(embeddings,f,board,out)
            expected={"cluster_comparison.png","cluster_metrics.png","interactive_clusters.html",
                      "interactive_clusters_3d.html","ward_dendrogram.png","embedding_comparison.png",
                      "embedding_metrics.png","interactive_embeddings.html"}
            self.assertEqual(expected,{p.name for p in out.iterdir()})
            self.assertTrue(all(p.stat().st_size>1000 for p in out.iterdir()))
            self.assertIn("plotly", (out/"interactive_clusters.html").read_text()[:10000].lower())


if __name__=="__main__":
    unittest.main()
