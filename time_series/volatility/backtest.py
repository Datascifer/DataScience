"""Rolling one-step conditional variance forecasts, not price or return predictions."""
import argparse
from pathlib import Path
import warnings
from time import perf_counter
import numpy as np
import pandas as pd
from arch import arch_model
from threadpoolctl import threadpool_limits
from time_series.common import load_data,validate
from time_series.visualization.plots import volatility_plots


def forecast(history,model,decay=.94):
    h=np.asarray(history,dtype=float)
    if len(h)<40 or not 0<decay<1: raise ValueError("Insufficient history or invalid decay")
    if model=="constant_variance": return max(float(np.mean(h*h)),1e-10),True,""
    if model=="ewma":
        v=float(np.mean(h[:min(20,len(h))]**2))
        for value in h[min(20,len(h)):]:v=decay*v+(1-decay)*value**2
        return max(v,1e-10),True,""
    if model!="garch": raise ValueError("Unknown volatility model")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit=arch_model(h,mean="Zero",vol="GARCH",p=1,q=1,dist="normal",rescale=False).fit(disp="off")
        v=float(fit.forecast(horizon=1,reindex=False).variance.iloc[-1,0])
    if not np.isfinite(v) or v<=0: raise ValueError("Invalid GARCH variance")
    return v,fit.convergence_flag==0," | ".join(dict.fromkeys(str(w.message) for w in caught))


def backtest(frame,origins=36,window=None,decay=.94):
    f=validate(frame)
    if not 1<=origins<=len(f)-40 or (window is not None and window<40): raise ValueError("Invalid volatility origins/window")
    rows=[]
    for i in range(len(f)-origins,len(f)):
        history=f.target.iloc[:i] if window is None else f.target.iloc[max(0,i-window):i]
        for name in ("constant_variance","ewma","garch"):
            start=perf_counter();v,converged,warning=forecast(history,name,decay)
            proxy=float(f.target.iloc[i]**2)
            row=dict(model=name,origin=f.timestamp.iloc[i-1],timestamp=f.timestamp.iloc[i],
                     variance=v,squared_observation=proxy,qlike=np.log(v)+proxy/v,
                     fit_seconds=perf_counter()-start,converged=converged,fit_warnings=warning)
            if "true_variance" in f: row["true_variance"]=f.true_variance.iloc[i]
            rows.append(row)
    points=pd.DataFrame(rows)
    metrics=points.groupby("model",as_index=False).agg(mean_qlike=("qlike","mean"),
        failed_convergence=("converged",lambda s:int((~s).sum())),origins=("variance","size"))
    if "true_variance" in points:
        truth_rmse=points.assign(sq=(points.variance-points.true_variance)**2).groupby("model").sq.mean().pow(.5)
        metrics["true_variance_rmse"]=metrics.model.map(truth_rmse)
    return metrics,points


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path)
    p.add_argument("--origins",type=int,default=36);p.add_argument("--window",type=int)
    p.add_argument("--decay",type=float,default=.94);p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/volatility"))
    a=p.parse_args(argv);out=a.output_dir;out.mkdir(parents=True,exist_ok=True);f=load_data("volatility",a.input)
    with threadpool_limits(limits=1):
        board,points=backtest(f,a.origins,a.window,a.decay)
        board.to_csv(out/"metrics.csv",index=False);points.to_csv(out/"variance_forecasts.csv",index=False)
        volatility_plots(f,points,out)
    print(board.to_string(index=False))


if __name__=="__main__":main()
