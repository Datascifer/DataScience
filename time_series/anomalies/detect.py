"""Causal point anomaly detection with frozen train-only detectors."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score,recall_score,f1_score,average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
from time_series.common import load_data,validate,SCENARIOS
from time_series.visualization.plots import anomaly_plots


def causal_features(y,period=7):
    """Current measurement and history only; no centered/forward rolling window."""
    y=pd.Series(np.asarray(y,dtype=float))
    past=y.shift(1)
    median=past.rolling(period,min_periods=period).median()
    # Causal median absolute deviation, computed from each preceding window alone.
    mad=past.rolling(period,min_periods=period).apply(lambda z:np.median(np.abs(z-np.median(z))),raw=True)
    return pd.DataFrame({"seasonal_residual":y-y.shift(period),"delta":y-y.shift(1),
                         "past_median_residual":y-median,"past_mad":mad})


def detect(frame,period=7,train_fraction=.65,contamination=.04,seed=44):
    f=validate(frame)
    if period<2 or not .4<=train_fraction<=.85 or not 0<contamination<.5:
        raise ValueError("Invalid causal detector settings")
    cutoff=int(len(f)*train_fraction)
    X=causal_features(f.target,period)
    if cutoff-period<20: raise ValueError("Insufficient causal training observations")
    train=X.iloc[period:cutoff].to_numpy();test=X.iloc[cutoff:].to_numpy()
    scaler=StandardScaler().fit(train);tr=scaler.transform(train);te=scaler.transform(test)
    # A robust absolute residual score with a declared training quantile threshold.
    robust_tr=np.abs(train[:,0]-np.median(train[:,0]))
    robust_te=np.abs(test[:,0]-np.median(train[:,0]))
    threshold=np.quantile(robust_tr,1-contamination)
    outputs={"seasonal_residual":(robust_te,robust_te>threshold)}
    models={"isolation_forest":IsolationForest(n_estimators=100,contamination=contamination,
                                                random_state=seed,n_jobs=1),
            "local_outlier_factor":LocalOutlierFactor(n_neighbors=min(20,len(tr)-1),novelty=True,
                                                       contamination=contamination,n_jobs=1)}
    # Only score unseen rows with novelty=True. Score signs inverted so larger means more anomalous.
    for name,model in models.items():
        model.fit(tr);outputs[name]=(-model.decision_function(te),model.predict(te)==-1)
    rows=[];parts=[]
    truth=f.anomaly_event.iloc[cutoff:].to_numpy(dtype=int) if "anomaly_event" in f else None
    for name,(score,flag) in outputs.items():
        part=pd.DataFrame({"model":name,"timestamp":f.timestamp.iloc[cutoff:].to_numpy(),
                           "target":f.target.iloc[cutoff:].to_numpy(),"anomaly_score":score,"flag":flag.astype(int)})
        row={"model":name,"train_rows":cutoff-period,"test_rows":len(test),"flags":int(flag.sum()),
             "precision":np.nan,"recall":np.nan,"f1":np.nan,"average_precision":np.nan,"roc_auc":np.nan}
        if truth is not None:
            part["reference_event"]=truth
            row.update(precision=precision_score(truth,flag,zero_division=0),recall=recall_score(truth,flag,zero_division=0),
                       f1=f1_score(truth,flag,zero_division=0))
            if np.unique(truth).size==2: row.update(average_precision=average_precision_score(truth,score),roc_auc=roc_auc_score(truth,score))
        rows.append(row);parts.append(part)
    return pd.DataFrame(rows),pd.concat(parts,ignore_index=True),cutoff


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scenario",choices=SCENARIOS,default="anomalies")
    p.add_argument("--input",type=Path);p.add_argument("--period",type=int,default=7)
    p.add_argument("--train-fraction",type=float,default=.65);p.add_argument("--contamination",type=float,default=.04)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/anomalies"))
    a=p.parse_args(argv);out=a.output_dir/a.scenario;out.mkdir(parents=True,exist_ok=True);frame=load_data(a.scenario,a.input)
    with threadpool_limits(limits=1):
        board,points,cutoff=detect(frame,a.period,a.train_fraction,a.contamination)
        board.to_csv(out/"metrics.csv",index=False);points.to_csv(out/"detections.csv",index=False)
        anomaly_plots(frame,points,cutoff,out)
    print(board.to_string(index=False))


if __name__=="__main__":main()
