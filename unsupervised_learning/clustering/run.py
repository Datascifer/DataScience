"""Compare clustering algorithms without choosing a winner from synthetic labels."""
import argparse
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from unsupervised_learning.common import load_data,features,prepare,SCENARIOS
from unsupervised_learning.clustering.models import registry,fit_labels,MODEL_NAMES
from unsupervised_learning.evaluation.metrics import scores
from unsupervised_learning.visualization.plots import cluster_plots


def compare(frame, models=None, k=3, seed=44):
    X=features(frame); a=prepare(X)
    truth=frame.reference_label.to_numpy() if "reference_label" in frame else None
    assignments={}; rows=[]; profiles=[]; confidence=[]
    available=registry(k,seed,len(a))
    selected=list(available) if models is None else list(models)
    if not selected or set(selected)-set(available) or len(set(selected))!=len(selected):
        raise ValueError("Model choices must be unique and supported")
    ids=frame["row_id"].to_numpy() if "row_id" in frame else np.arange(len(X))
    for name in selected:
        model=available[name]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start=perf_counter(); labels=fit_labels(model,a); elapsed=perf_counter()-start
        assignments[name]=labels
        row=dict(model=name,fit_seconds=elapsed,**scores(a,labels,truth),
                 fit_warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught)))
        if hasattr(model,"converged_"): row["converged"]=bool(model.converged_)
        if name=="gaussian_mixture":
            row.update(gmm_aic=model.aic(a),gmm_bic=model.bic(a))
        rows.append(row)
        for label in np.unique(labels):
            group=X.iloc[np.flatnonzero(labels==label)]
            profiles.append(dict(model=name,cluster=int(label),rows=len(group),**group.mean().to_dict()))
        if hasattr(model,"predict_proba"):
            p=model.predict_proba(a)
            confidence.extend(dict(model=name,row_id=rid,cluster=int(label),max_component_probability=float(prob))
                              for rid,label,prob in zip(ids,labels,p.max(axis=1)))
    return (pd.DataFrame(rows),assignments,pd.DataFrame(profiles),
            pd.DataFrame(confidence,columns=["model","row_id","cluster","max_component_probability"]),a)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",choices=SCENARIOS,default="moons")
    p.add_argument("--input",type=Path)
    p.add_argument("--models",nargs="+",choices=MODEL_NAMES)
    p.add_argument("--k",type=int,default=3,help="Requested cluster count for algorithms that require one; never inferred from reference labels")
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iv/clustering"))
    args=p.parse_args(argv)
    frame=load_data(args.scenario,args.input);out=args.output_dir/args.scenario;out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        board,labels,profiles,confidence,a=compare(frame,args.models,args.k,args.seed)
        board.to_csv(out/"cluster_metrics.csv",index=False)
        profiles.to_csv(out/"cluster_profiles.csv",index=False)
        confidence.to_csv(out/"mixture_membership.csv",index=False)
        metadata=frame[[c for c in ("row_id","reference_label","latent_coordinate") if c in frame]].copy()
        if "row_id" not in metadata: metadata["row_id"]=np.arange(len(frame))
        pd.concat([metadata,pd.DataFrame(labels,index=frame.index)],axis=1).to_csv(out/"assignments.csv",index=False)
        cluster_plots(a,frame,labels,board,out)
    print(board[["model","n_clusters","coverage","silhouette","ari_all"]].to_string(index=False))


if __name__=="__main__":
    main()
