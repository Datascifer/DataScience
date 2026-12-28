"""Optional, explicitly local MLflow import of completed benchmark results.

Install MLflow separately. No remote tracking URI is accepted.
"""
import argparse
import json
from pathlib import Path
import pandas as pd


def log_completed_run(directory,tracking_db):
    import os
    os.environ.setdefault('MLFLOW_ENABLE_TELEMETRY','false')
    import mlflow
    directory=Path(directory)
    db=Path(tracking_db).resolve()
    db.parent.mkdir(parents=True,exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    experiment_name="datascience-classical-ml"
    exp=mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        artifact_dir=(db.parent/"mlflow_artifacts").resolve()
        artifact_dir.mkdir(parents=True,exist_ok=True)
        mlflow.create_experiment(experiment_name,artifact_location=artifact_dir.as_uri())
        exp=mlflow.get_experiment_by_name(experiment_name)
    if not exp.artifact_location.startswith("file://"):
        raise ValueError("Only local MLflow artifact storage is supported")
    mlflow.set_experiment(experiment_name)
    summary=json.loads((directory/"holdout_summary.json").read_text())
    board=pd.read_csv(directory/"training_cv.csv")
    winner=board.loc[board.model==summary["model"]].iloc[0]
    with mlflow.start_run(run_name=f"{directory.name}-{summary['model']}") as run:
        mlflow.log_param("selected_model",summary["model"])
        mlflow.log_param("scenario",directory.name)
        mlflow.log_metric("training_cv_mean",float(winner.cv_mean))
        mlflow.log_metrics({key:float(value) for key,value in summary.items() if isinstance(value,(int,float)) and pd.notna(value)})
        for name in ("training_cv.csv","holdout_summary.json","holdout_predictions.csv"):
            mlflow.log_artifact(str(directory/name))
        return run.info.run_id


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_directory",type=Path)
    parser.add_argument("--tracking-db",type=Path,default=Path("outputs/phase_iii/mlflow.db"))
    args=parser.parse_args()
    print(log_completed_run(args.benchmark_directory,args.tracking_db))
