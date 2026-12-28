"""Chronological model comparison, optional embargo, then one selected final holdout."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from time_series.common import load_data,validate,expanding_splits,SCENARIOS
from time_series.forecasting.models import predict,BASE_MODELS,MODELS
from time_series.forecasting.metrics import metrics
from time_series.visualization.plots import forecast_plots


def evaluate(name, frame, train_slice, test_slice, period=7, seed=44):
    train=frame.iloc[train_slice]
    total=test_slice.stop-train_slice.stop
    gap=test_slice.start-train_slice.stop
    if gap<0 or len(train)==0: raise ValueError("Temporal split overlap")
    future_x=frame.x_known.iloc[train_slice.stop:test_slice.stop].to_numpy() if name=="sarimax" else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start=perf_counter(); f=predict(name,train,total,period,future_x,seed);elapsed=perf_counter()-start
    if len(f.mean)!=total: raise ValueError("Invalid forecast length")
    actual=frame.target.iloc[test_slice].to_numpy()
    pred=f.mean[gap:];lo=f.lower[gap:];hi=f.upper[gap:]
    row=dict(model=name,train_start=train.timestamp.iloc[0],origin=train.timestamp.iloc[-1],
             validation_start=frame.timestamp.iloc[test_slice.start],gap=gap,horizon=len(actual),
             fit_predict_seconds=elapsed,converged=f.converged,
             fit_warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught)),
             **metrics(actual,pred,train.target.to_numpy(),period,lo,hi))
    detail=pd.DataFrame({"model":name,"origin":train.timestamp.iloc[-1],
        "timestamp":frame.timestamp.iloc[test_slice].to_numpy(),"lead":np.arange(gap+1,total+1),
        "actual":actual,"prediction":pred,"lower_95":lo,"upper_95":hi})
    return row,detail


def backtest(frame,models=None,period=7,horizon=14,folds=3,gap=0,window=None,seed=44):
    frame=validate(frame)
    if horizon<1 or len(frame)<=horizon+gap or period<2: raise ValueError("Invalid holdout")
    available=list(BASE_MODELS)
    if "x_known" in frame: available.append("sarimax")
    if "companion" in frame: available.append("var")
    available.append("xgboost_lags")
    selected=[name for name in available if name!="xgboost_lags"] if models is None else list(models)
    if not selected or len(set(selected))!=len(selected) or set(selected)-set(available):
        raise ValueError("Unknown, duplicate, or scenario-incompatible model")
    final_start=len(frame)-horizon
    # Keep the final gap and holdout completely outside model selection.
    dev_end=final_start-gap
    splits=list(expanding_splits(dev_end,horizon,folds,gap,window,max(36,3*period)))
    rows=[];details=[]
    for model in selected:
        for fold,(tr,va) in enumerate(splits,1):
            row,detail=evaluate(model,frame,tr,va,period,seed)
            rows.append(dict(fold=fold,**row));details.append(detail.assign(fold=fold))
    fold_metrics=pd.DataFrame(rows)
    board=fold_metrics.groupby("model",as_index=False).agg(cv_mae=("mae","mean"),cv_rmse=("rmse","mean"),
        cv_mase=("mase","mean"),cv_smape=("smape_percent","mean"),folds=("fold","count"),
        failed_convergence=("converged",lambda s:int((s==False).sum()))).sort_values(["cv_mae","model"]).reset_index(drop=True)
    # Do not silently choose a non-converged model when a converged alternative exists.
    eligible=board[board.failed_convergence==0]
    if eligible.empty: raise RuntimeError("No eligible converged CV candidate")
    winner=eligible.model.iloc[0]
    tr=slice(0 if window is None else max(0,dev_end-window),dev_end)
    row,holdout=evaluate(winner,frame,tr,slice(final_start,len(frame)),period,seed)
    return board,fold_metrics,pd.concat(details,ignore_index=True),pd.DataFrame([row]),holdout


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",choices=SCENARIOS,default="trend_seasonal")
    p.add_argument("--input",type=Path);p.add_argument("--models",nargs="+",choices=MODELS)
    p.add_argument("--period",type=int,default=7);p.add_argument("--horizon",type=int,default=14)
    p.add_argument("--folds",type=int,default=3);p.add_argument("--gap",type=int,default=0)
    p.add_argument("--window",type=int);p.add_argument("--seed",type=int,default=44)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/forecasting"))
    a=p.parse_args(argv);frame=load_data(a.scenario,a.input);out=a.output_dir/a.scenario;out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        board,folds,cv,summary,holdout=backtest(frame,a.models,a.period,a.horizon,a.folds,a.gap,a.window,a.seed)
        for name,table in [("leaderboard",board),("fold_metrics",folds),("cv_forecasts",cv),
                           ("holdout_metrics",summary),("holdout_forecast",holdout)]:
            table.to_csv(out/f"{name}.csv",index=False)
        (out/"configuration.json").write_text(json.dumps(vars(a),default=str,indent=2)+"\n")
        forecast_plots(frame,board,folds,cv,holdout,out)
    print(board.to_string(index=False));print("Selected holdout:",summary[["model","mae","rmse","mase"]].to_string(index=False))


if __name__=="__main__":main()
