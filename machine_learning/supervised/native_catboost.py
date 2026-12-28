"""Native CatBoost categorical support on the mixed synthetic fixture."""
import argparse
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from machine_learning.common import load_data,split_data
from machine_learning.supervised.ensemble import native_catboost
from sklearn.metrics import accuracy_score,f1_score


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/native_catboost"))
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    X,Xt,y,yt,_=split_data(load_data("mixed"),"classification")
    with threadpool_limits(limits=1):
        model,pred=native_catboost(X,y,Xt)
        pd.DataFrame([{"accuracy":accuracy_score(yt,pred),
                       "macro_f1":f1_score(yt,pred,average="macro")}]).to_csv(a.output_dir/"holdout.csv",index=False)
        # Save CatBoost's own format in the ignored local output directory.
        model.save_model(str(a.output_dir/"native_model.cbm"))
