"""Retrospective structural-break analysis (NOT an online early-warning detector)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import ruptures as rpt
from time_series.common import load_data,validate,SCENARIOS
from time_series.visualization.plots import change_plots


def match_events(truth,pred,tolerance=3):
    """One-to-one earliest feasible matching for ordered point events."""
    if tolerance<0: raise ValueError("Negative tolerance")
    a=sorted(set(truth));b=sorted(set(pred));i=j=tp=0
    while i<len(a) and j<len(b):
        if b[j]<a[i]-tolerance: j+=1
        elif b[j]>a[i]+tolerance: i+=1
        else: tp+=1;i+=1;j+=1
    precision=tp/len(b) if b else 0.
    recall=tp/len(a) if a else np.nan
    return {"matches":tp,"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if np.isfinite(recall) and precision+recall>0 else (0. if a else np.nan)}


def detect(frame,penalty=10.,n_breaks=2,min_size=7,tolerance=3):
    f=validate(frame);n=len(f)
    if penalty<=0 or n_breaks<1 or min_size<2 or (n_breaks+1)*min_size>n:
        raise ValueError("Invalid change-point settings")
    y=f.target.to_numpy();scale=y.std()
    if scale<=0: raise ValueError("Constant signal cannot be standardized")
    a=(y-y.mean())/scale
    models={"pelt":rpt.Pelt(model="l2",min_size=min_size,jump=1).fit(a).predict(pen=penalty),
            "binary_segmentation":rpt.Binseg(model="l2",min_size=min_size,jump=1).fit(a).predict(n_bkps=n_breaks)}
    rows=[];parts=[]
    truth=np.flatnonzero(f.change_point.to_numpy()) if "change_point" in f else None
    for name,points in models.items():
        # ruptures returns exclusive segment endpoints including n, not an event at n.
        found=[int(i) for i in points if 0<i<n]
        score=match_events(truth,found,tolerance) if truth is not None else dict(matches=np.nan,precision=np.nan,recall=np.nan,f1=np.nan)
        rows.append(dict(model=name,breaks=len(found),tolerance=tolerance,**score))
        parts.extend(dict(model=name,index=i,timestamp=f.timestamp.iloc[i]) for i in found)
    return pd.DataFrame(rows),pd.DataFrame(parts,columns=["model","index","timestamp"])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scenario",choices=SCENARIOS,default="regime")
    p.add_argument("--input",type=Path);p.add_argument("--penalty",type=float,default=10)
    p.add_argument("--n-breaks",type=int,default=2);p.add_argument("--min-size",type=int,default=7)
    p.add_argument("--tolerance",type=int,default=3);p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/change_points"))
    a=p.parse_args(argv);f=load_data(a.scenario,a.input);out=a.output_dir/a.scenario;out.mkdir(parents=True,exist_ok=True)
    board,points=detect(f,a.penalty,a.n_breaks,a.min_size,a.tolerance)
    board.to_csv(out/"metrics.csv",index=False);points.to_csv(out/"breaks.csv",index=False);change_plots(f,points,out)
    print(board.to_string(index=False))


if __name__=="__main__":main()
