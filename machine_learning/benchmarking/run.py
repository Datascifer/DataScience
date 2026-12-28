"""Compare models only on training CV folds; evaluate the CV winner once on holdout."""
import argparse
import io
import json
from pathlib import Path
from time import perf_counter,process_time
import tracemalloc
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier,StackingRegressor,VotingClassifier,VotingRegressor
from sklearn.metrics import f1_score,mean_squared_error
from threadpoolctl import threadpool_limits
from machine_learning.common import CLASSIFICATION,REGRESSION,load_data,split_data,make_cv
from machine_learning.supervised.classification import classifier_models
from machine_learning.supervised.regression import regressor_models
from machine_learning.preprocessing.pipelines import model_pipeline
from machine_learning.evaluation.metrics import classification_scores,regression_scores
from machine_learning.evaluation.plots import leaderboard_plot,classification_plots,regression_plots

COUNT_MODELS={"multinomial_nb","bernoulli_nb","complement_nb"}
META=(StackingClassifier,StackingRegressor,VotingClassifier,VotingRegressor)


def workflow(name,estimator,task):
    # For stacking, each base estimator owns its pipeline so inner-CV
    # predictions never use preprocessing fit on their validation fold.
    if isinstance(estimator,META):
        model=clone(estimator)
        model.set_params(estimators=[(k,model_pipeline(clone(v),task)) for k,v in estimator.estimators])
        return model
    return model_pipeline(clone(estimator),task,count_features=name in COUNT_MODELS)


def cross_validate_model(model,X,y,task,cv,groups=None):
    scores,fit_times,pred_times=[],[],[]
    for tr,va in cv.split(X,y,groups):
        if task=="classification" and (y.iloc[tr].nunique()!=y.nunique() or y.iloc[va].nunique()!=y.nunique()):
            raise ValueError("A CV fold is missing a class; reduce folds or revise group split")
        candidate=clone(model)
        start=perf_counter();candidate.fit(X.iloc[tr],y.iloc[tr]);fit_times.append(perf_counter()-start)
        start=perf_counter();pred=np.asarray(candidate.predict(X.iloc[va])).ravel();pred_times.append(perf_counter()-start)
        scores.append(f1_score(y.iloc[va],pred,average="macro",zero_division=0) if task=="classification"
                      else mean_squared_error(y.iloc[va],pred)**.5)
    return {"cv_mean":float(np.mean(scores)),"cv_sd":float(np.std(scores,ddof=1)),
            "cv_fit_seconds":float(np.mean(fit_times)),"cv_predict_seconds":float(np.mean(pred_times))}


def compare(frame,task,scenario,models=None,boosters=True,grouped=False,folds=3,seed=44):
    X_train,X_test,y_train,y_test,groups=split_data(frame,task,grouped,seed)
    registry=classifier_models(scenario,boosters,seed) if task=="classification" else regressor_models(scenario,boosters,seed)
    if grouped:
        # sklearn stacking's inner CV does not receive the group key here.
        registry.pop("stacking",None)
    selected=list(registry) if models is None else models
    if not selected or set(selected)-set(registry): raise ValueError(f"Unsupported models: {set(selected)-set(registry)}")
    if set(selected)&COUNT_MODELS:
        if not all(pd.api.types.is_numeric_dtype(X_train[c]) for c in X_train) or (X_train.select_dtypes("number")<0).any().any() or (X_test.select_dtypes("number")<0).any().any():
            raise ValueError("Count-based NB requires nonnegative numeric inputs")
    cv=make_cv(task,grouped,folds,seed)
    workflows={name:workflow(name,registry[name],task) for name in selected}
    board=pd.DataFrame([{"model":name,"cv_metric":"macro_f1" if task=="classification" else "rmse",
                         **cross_validate_model(model,X_train,y_train,task,cv,groups)}
                        for name,model in workflows.items()])
    board=board.sort_values("cv_mean",ascending=task=="regression").reset_index(drop=True)
    winner=board.model.iloc[0]
    model=clone(workflows[winner])
    # Time a single final fit; tracemalloc counts Python-tracked allocations,
    # not process RSS or every native-library allocation.
    tracemalloc.start()
    try:
        start=perf_counter();cpu_start=process_time()
        model.fit(X_train,y_train)
        fit_seconds=perf_counter()-start;fit_cpu_seconds=process_time()-cpu_start
        _,peak_python_fit_bytes=tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    start=perf_counter();cpu_start=process_time()
    pred=np.asarray(model.predict(X_test)).ravel()
    predict_seconds=perf_counter()-start;predict_cpu_seconds=process_time()-cpu_start
    metrics=(classification_scores(y_test,pred,model.predict_proba(X_test),model.classes_)
             if task=="classification" else regression_scores(y_test,pred))
    buffer=io.BytesIO();joblib.dump(model,buffer,compress=3)
    summary={"model":winner,"train_rows":len(X_train),"test_rows":len(X_test),
             "fit_seconds":fit_seconds,"predict_seconds":predict_seconds,
             "fit_cpu_seconds":fit_cpu_seconds,"predict_cpu_seconds":predict_cpu_seconds,
             "peak_python_fit_bytes":peak_python_fit_bytes,
             "serialized_model_bytes":buffer.tell(),**metrics}
    return board,summary,model,X_test,y_test


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario",choices=[*CLASSIFICATION,*REGRESSION],default="nonlinear")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--models",nargs="+",help="Model names; omit for all valid models")
    parser.add_argument("--no-boosters",action="store_true",help="scikit-learn-only comparison")
    parser.add_argument("--grouped",action="store_true")
    parser.add_argument("--folds",type=int,default=3)
    parser.add_argument("--save-model",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/benchmark"))
    args=parser.parse_args()
    task="classification" if args.scenario in CLASSIFICATION else "regression"
    out=args.output_dir/args.scenario
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        board,summary,model,X,y=compare(load_data(args.scenario,args.input),task,args.scenario,
            args.models,not args.no_boosters,args.grouped,args.folds)
        board.to_csv(out/"training_cv.csv",index=False)
        (out/"holdout_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        pd.DataFrame({"observed":y,"predicted":np.asarray(model.predict(X)).ravel()},index=y.index).to_csv(out/"holdout_predictions.csv")
        leaderboard_plot(board,task,out)
        if task=="classification": classification_plots(y,model,X,out)
        else: regression_plots(y,model.predict(X),out)
        if args.save_model: joblib.dump(model,out/"selected_model.joblib",compress=3)
    print(board.to_string(index=False))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
