"""Bounded grid, random, Optuna and nested CV; holdout never used for tuning."""
import argparse
from pathlib import Path
from scipy.stats import loguniform
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV,RandomizedSearchCV,cross_validate,
    learning_curve,validation_curve)
from threadpoolctl import threadpool_limits
from visualization.common import save_png
import matplotlib.pyplot as plt
from machine_learning.common import load_data,split_data,make_cv
from machine_learning.preprocessing.pipelines import model_pipeline
from machine_learning.evaluation.metrics import classification_scores


def tune(X,y,method="grid",trials=6,seed=44):
    model=model_pipeline(LogisticRegression(max_iter=2000,random_state=seed),"classification")
    cv=make_cv("classification",seed=seed)
    if method=="grid":
        search=GridSearchCV(model,{"model__C":[.03,.3,3.,30.]},cv=cv,scoring="f1_macro",n_jobs=1,refit=True,error_score="raise")
    elif method=="random":
        search=RandomizedSearchCV(model,{"model__C":loguniform(.03,30.)},n_iter=trials,random_state=seed,
            cv=cv,scoring="f1_macro",n_jobs=1,refit=True,error_score="raise")
    elif method=="optuna":
        import optuna
        from sklearn.model_selection import cross_val_score
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed))
        def objective(trial):
            model.set_params(model__C=trial.suggest_float("C",.03,30.,log=True))
            return float(cross_val_score(model,X,y,cv=cv,scoring="f1_macro",n_jobs=1,error_score="raise").mean())
        study.optimize(objective,n_trials=trials,n_jobs=1)
        return model.set_params(model__C=study.best_params["C"]).fit(X,y),float(study.best_value),study.best_params["C"]
    else: raise ValueError("Unknown search method")
    search.fit(X,y)
    return search.best_estimator_,float(search.best_score_),float(search.best_params_["model__C"])


def nested_scores(X,y):
    model=model_pipeline(LogisticRegression(max_iter=2000),"classification")
    inner=GridSearchCV(model,{"model__C":[.03,.3,3.,30.]},cv=make_cv("classification",seed=45),
                      scoring="f1_macro",n_jobs=1,error_score="raise")
    return cross_validate(inner,X,y,cv=make_cv("classification",seed=44),
                          scoring="f1_macro",n_jobs=1,error_score="raise")["test_score"]


def render_curves(model,X,y,out):
    cv=make_cv("classification")
    sizes,tr,va=learning_curve(model,X,y,train_sizes=[.4,.7,1.],cv=cv,
                               scoring="f1_macro",n_jobs=1,shuffle=True,random_state=44,error_score="raise")
    values=[.03,.1,.3,1.,3.,10.,30.]
    trv,vav=validation_curve(model,X,y,param_name="model__C",param_range=values,
                              cv=cv,scoring="f1_macro",n_jobs=1,error_score="raise")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,x,a,b in [(axes[0],sizes,tr,va),(axes[1],values,trv,vav)]:
        ax.plot(x,a.mean(axis=1),"o-",label="Training")
        ax.plot(x,b.mean(axis=1),"o-",label="CV validation")
        ax.set_ylabel("Macro F1");ax.legend()
    axes[0].set(xlabel="Training rows",title="Learning curve")
    axes[1].set(xlabel="C (log scale)",title="Validation curve",xscale="log")
    fig.tight_layout();save_png(fig,out/"learning_validation_curves.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=6)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/tuning"))
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    X,Xt,y,yt,_=split_data(load_data("linear"),"classification")
    with threadpool_limits(limits=1):
        results=[(method,*tune(X,y,method,args.trials)) for method in ("grid","random","optuna")]
        rows=pd.DataFrame([{"search":method,"training_cv_f1":score,"C":c} for method,_,score,c in results])
        rows.to_csv(args.output_dir/"search_comparison.csv",index=False)
        pd.DataFrame({"nested_outer_f1":nested_scores(X,y)}).to_csv(args.output_dir/"nested_cv.csv",index=False)
        method,best,_,_=max(results,key=lambda r:r[2])
        pd.DataFrame([{"search":method,**classification_scores(yt,best.predict(Xt),best.predict_proba(Xt),best.classes_)}]).to_csv(args.output_dir/"selected_holdout.csv",index=False)
        render_curves(best,X,y,args.output_dir)
