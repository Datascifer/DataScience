"""Numeric-only imbalance workflows; calibration and threshold on training OOF data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import brier_score_loss,precision_recall_curve,f1_score
from threadpoolctl import threadpool_limits
from machine_learning.common import load_data,split_data,make_cv
from machine_learning.preprocessing.pipelines import model_pipeline
from machine_learning.evaluation.metrics import classification_scores
from machine_learning.evaluation.plots import classification_plots


def compare_imbalance(frame):
    X,Xt,y,yt,_=split_data(frame,"classification")
    if X.select_dtypes("number").shape[1]!=X.shape[1] or y.nunique()!=2:
        raise ValueError("This SMOTE example supports binary, continuous numeric predictors only")
    variants={"baseline":model_pipeline(LogisticRegression(max_iter=2000),"classification"),
              "balanced_weight":model_pipeline(LogisticRegression(max_iter=2000,class_weight="balanced"),"classification"),
              "smote":model_pipeline(LogisticRegression(max_iter=2000),"classification",sampling="smote"),
              "undersample":model_pipeline(LogisticRegression(max_iter=2000),"classification",sampling="undersample")}
    rows=[]
    cv=make_cv("classification")
    for name,model in variants.items():
        prediction=cross_val_predict(model,X,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]
        rows.append({"method":name,"oof_macro_f1":f1_score(y,prediction>=.5,average="macro",zero_division=0),
                     "oof_brier":brier_score_loss(y,prediction)})
    methods=pd.DataFrame(rows)
    best_name=methods.sort_values("oof_macro_f1",ascending=False).method.iloc[0]
    # Each outer fold calibrates its own inner training splits; no holdout calibration.
    calibrators={method:CalibratedClassifierCV(clone(variants[best_name]),method=method,cv=3)
                 for method in ("sigmoid","isotonic")}
    calibration=[]
    for method,model in calibrators.items():
        prob=cross_val_predict(model,X,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]
        calibration.append((method,brier_score_loss(y,prob),prob))
    method,brier,oof=min(calibration,key=lambda row:row[1])
    precision,recall,thresholds=precision_recall_curve(y,oof)
    score=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],
                    out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])>0)
    threshold=float(thresholds[np.argmax(score)]) # maximize minority-class F1 on training OOF only
    final=calibrators[method].fit(X,y)
    prob=final.predict_proba(Xt)
    default=classification_scores(yt,final.predict(Xt),prob,final.classes_)
    adjusted=classification_scores(yt,(prob[:,1]>=threshold).astype(int),prob,final.classes_)
    result=pd.DataFrame([{"rule":"default_.5","threshold":.5,**default},
                         {"rule":"training_oof_selected","threshold":threshold,**adjusted}])
    return methods,pd.DataFrame([{"calibration":m,"training_oof_brier":b} for m,b,_ in calibration]),result,final,Xt,yt


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/imbalance"))
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        methods,calibration,result,model,X,y=compare_imbalance(load_data("imbalanced"))
        methods.to_csv(args.output_dir/"sampling_comparison.csv",index=False)
        calibration.to_csv(args.output_dir/"calibration_comparison.csv",index=False)
        result.to_csv(args.output_dir/"holdout_threshold_comparison.csv",index=False)
        # Plots show the default threshold; adjusted threshold is separately labeled in CSV.
        classification_plots(y,model,X,args.output_dir)
