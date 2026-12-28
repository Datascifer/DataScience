"""Training-only feature selection and interaction comparison."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from machine_learning.common import load_data,split_data,make_cv
from machine_learning.preprocessing.pipelines import model_pipeline
from machine_learning.benchmarking.run import cross_validate_model


def compare_features(frame,task="classification"):
    X,_,y,_,_=split_data(frame,task)
    estimator=LogisticRegression(max_iter=2000) if task=="classification" else Ridge()
    variants={"baseline":model_pipeline(estimator,task),
              "interactions":model_pipeline(estimator,task,interactions=True),
              "univariate":model_pipeline(estimator,task,selection="univariate",k=min(5,X.shape[1])),
              "l1":model_pipeline(estimator,task,selection="l1"),
              "rfe":model_pipeline(estimator,task,selection="rfe",k=min(5,X.shape[1]))}
    rows=[]
    for name,model in variants.items():
        metrics=cross_validate_model(model,X,y,task,make_cv(task),None)
        fitted=clone(model).fit(X,y)
        names=fitted.named_steps["preprocess"].get_feature_names_out()
        if "select" in fitted.named_steps:
            names=names[fitted.named_steps["select"].get_support()]
        rows.append({"strategy":name,"features_after_selection":len(names),
                     "training_fit_features":"|".join(names),**metrics})
    return pd.DataFrame(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario",choices=["high_dimensional","regression"],default="high_dimensional")
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/features"))
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        result=compare_features(load_data(args.scenario),"classification" if args.scenario=="high_dimensional" else "regression")
        result.to_csv(args.output_dir/"feature_comparison.csv",index=False)
    print(result.drop(columns="training_fit_features").to_string(index=False))
