"""Local reference ETL, cross-validation, ONNX parity and monitoring."""

import argparse
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import dask
import duckdb
import numpy as np
import onnxruntime as ort
import optuna
import pandas as pd
import pandera.pandas as pa
import polars as pl
from scipy.stats import ks_2samp
from skl2onnx import to_onnx
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .charts import report


def generate(seed=42, n=600):
    X, y = make_classification(
        n_samples=n, n_features=6, n_informative=4, n_classes=3, random_state=seed
    )
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    frame["label"] = y
    frame["response"] = (
        X[:, 0] * 2 - X[:, 1] + np.random.default_rng(seed).normal(size=n)
    )
    return frame


def validate(frame):
    return pa.DataFrameSchema(
        {
            **{
                k: pa.Column(float, pa.Check(lambda s: np.isfinite(s)))
                for k in ["response", *[f"x{i}" for i in range(6)]]
            },
            "label": pa.Column(int, pa.Check.isin([0, 1, 2])),
        },
        strict=True,
    ).validate(frame)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(out="outputs/x", seed=42, track=False):
    start = time.perf_counter()
    tracemalloc.start()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    frame = validate(generate(seed))
    path = out / "source.csv"
    frame.to_csv(path, index=False)
    lazy = pl.scan_csv(path).with_columns(
        (pl.col("x0") * pl.col("x1")).alias("interaction")
    )
    lazy.collect().write_parquet(out / "features.parquet")
    with duckdb.connect() as db:
        df = db.execute(
            "SELECT * FROM read_parquet(?)", [str(out / "features.parquet")]
        ).df()
    X = df[[f"x{i}" for i in range(6)] + ["interaction"]].to_numpy(dtype="float32")
    y = df.label.to_numpy()
    r = df.response.to_numpy()
    tr, te = train_test_split(
        np.arange(len(y)), stratify=y, test_size=0.25, random_state=seed
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )

    def objective(trial):
        return cross_val_score(
            LogisticRegression(C=trial.suggest_float("C", 0.01, 10, log=True)),
            X[tr],
            y[tr],
            cv=cv,
            scoring="neg_log_loss",
        ).mean()

    study.optimize(objective, n_trials=4)
    model = LogisticRegression(**study.best_params).fit(X[tr], y[tr])
    p = model.predict_proba(X[te])
    folds = []
    for a, b in cv.split(X[tr], y[tr]):
        m = LogisticRegression().fit(X[tr[a]], y[tr[a]] == 1)
        folds.append((y[tr[b]] == 1, m.predict_proba(X[tr[b]])[:, 1]))
    pred = Ridge().fit(X[tr], r[tr]).predict(X[te])
    binary = LogisticRegression().fit(X[tr], y[tr] == 1).predict_proba(X[te])[:, 1]
    scores = report(out, y[te], p, folds, X[te], r[te], pred, binary)
    (out / "auc.txt").write_text(str(scores["Binary (class 1)"]))
    onnx = to_onnx(
        model, X[:1], options={id(model): {"zipmap": False}}, target_opset=17
    )
    (out / "model.onnx").write_bytes(onnx.SerializeToString())
    runtime = session(out / "model.onnx")
    onnx_p = runtime.run(None, {runtime.get_inputs()[0].name: X[te]})[1]
    np.testing.assert_allclose(onnx_p, p, atol=1e-5)
    shifted = X[te].copy()
    shifted[:, 0] += 3

    def measure(arr):
        return float(ks_2samp(X[tr, 0], arr[:, 0]).statistic)

    base, shift = dask.compute(
        *(dask.delayed(measure)(v) for v in [X[te], shifted]), scheduler="threads"
    )
    scores.update(
        accuracy=accuracy_score(y[te], p.argmax(1)),
        majority=float(np.mean(y[te] == np.bincount(y[tr]).argmax())),
        shift_accuracy=accuracy_score(y[te], model.predict(shifted)),
        ks=base,
        shift_ks=shift,
        mse=mean_squared_error(r[te], pred),
        mean_baseline_mse=mean_squared_error(r[te], np.full(len(te), r[tr].mean())),
    )
    pd.DataFrame(
        {
            "row": te,
            "label": y[te],
            "score": binary,
            "observed": r[te],
            "predicted": pred,
        }
    ).to_csv(out / "evaluation.csv", index=False)
    manifest = {
        "seed": seed,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(df),
        "params": study.best_params,
        "seconds": time.perf_counter() - start,
        "peak_python_bytes": tracemalloc.get_traced_memory()[1],
        "metrics": scores,
    }
    tracemalloc.stop()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if track:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str((out / "tracking.db").resolve()))
        with mlflow.start_run():
            mlflow.log_params(dict(seed=seed, **study.best_params))
            mlflow.log_metrics({k: v for k, v in scores.items() if " " not in k})
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/x")
    parser.add_argument("--track", action="store_true")
    print(run(**vars(parser.parse_args())))
