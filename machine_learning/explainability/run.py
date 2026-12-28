"""Post-hoc explanations on holdout; never use these results to tune the model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance,PartialDependenceDisplay
from threadpoolctl import threadpool_limits
from visualization.common import save_png
import matplotlib.pyplot as plt
from machine_learning.common import load_data,split_data
from machine_learning.preprocessing.pipelines import model_pipeline


def explain(frame,out):
    import shap
    X,Xt,y,yt,_=split_data(frame,"regression")
    model=model_pipeline(RandomForestRegressor(n_estimators=60,random_state=44,n_jobs=1),"regression").fit(X,y)
    permutation=permutation_importance(model,Xt,yt,scoring="neg_mean_absolute_error",n_repeats=5,random_state=44,n_jobs=1)
    table=pd.DataFrame({"feature":Xt.columns,"mean_score_decrease":permutation.importances_mean,
                        "sd":permutation.importances_std}).sort_values("mean_score_decrease",ascending=False)
    table.to_csv(out/"permutation_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.barh(table.feature,table.mean_score_decrease,xerr=table.sd);ax.invert_yaxis()
    ax.set(title="Holdout permutation importance",xlabel="Decrease in negative MAE")
    save_png(fig,out/"permutation_importance.png")
    display=PartialDependenceDisplay.from_estimator(model,X,features=["x1","x2"],kind="both",
        subsample=35,random_state=44,grid_resolution=30,n_jobs=1)
    save_png(display.figure_,out/"pdp_ice.png")
    transformed=model.named_steps["preprocess"].transform(Xt)
    tree=model.named_steps["model"]
    explanation=shap.TreeExplainer(tree)(transformed)
    # Regression TreeSHAP in prediction units; verify local additivity.
    np.testing.assert_allclose(explanation.base_values+explanation.values.sum(axis=1),
                               tree.predict(transformed),rtol=1e-5,atol=1e-5)
    shap.plots.beeswarm(explanation,show=False,max_display=10)
    save_png(plt.gcf(),out/"shap_beeswarm.png")
    pd.DataFrame({"transformed_feature":transformed.columns,"mean_abs_shap":np.abs(explanation.values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False).to_csv(out/"shap_importance.csv",index=False)
    return table,explanation


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iii/explainability"))
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        explain(load_data("regression"),args.output_dir)
