"""Publish local static diagnostics and offline interactive model comparisons."""
from visualization.common import save_png,save_html
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve


def leaderboard_plot(board,task,out):
    descending=task=="classification"
    order=board.sort_values("cv_mean",ascending=not descending)
    fig,ax=plt.subplots(figsize=(9,max(4,.30*len(order))))
    y=np.arange(len(order))
    ax.barh(y,order.cv_mean,xerr=order.cv_sd,color="steelblue",alpha=.85,capsize=2)
    ax.set_yticks(y,order.model);ax.invert_yaxis()
    ax.set(xlabel=f"Training CV {order.cv_metric.iloc[0]} (mean ± SD)",title="Model comparison (training folds only)")
    fig.tight_layout()
    save_png(fig,out/"cv_leaderboard.png")
    import plotly.express as px
    fig=px.bar(order,x="model",y="cv_mean",error_y="cv_sd",
               hover_data=["cv_fit_seconds","cv_predict_seconds"],title="Training-fold model comparison")
    fig.update_yaxes(title=order.cv_metric.iloc[0])
    save_html(fig,out/"cv_leaderboard.html")


def classification_plots(y,model,X,out):
    pred=np.asarray(model.predict(X)).ravel()
    prob=model.predict_proba(X)
    classes=np.asarray(model.classes_)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    sns.heatmap(confusion_matrix(y,pred,labels=classes),annot=True,fmt="d",cmap="Blues",
        xticklabels=classes,yticklabels=classes,ax=axes[0])
    axes[0].set(xlabel="Predicted",ylabel="Observed",title="Holdout confusion matrix")
    indices=[1] if len(classes)==2 else range(len(classes))
    for i in indices:
        b=(np.asarray(y)==classes[i]).astype(int)
        fpr,tpr,_=roc_curve(b,prob[:,i])
        precision,recall,_=precision_recall_curve(b,prob[:,i])
        axes[1].plot(fpr,tpr,label=str(classes[i]))
        axes[2].plot(recall,precision,label=str(classes[i]))
        axes[2].axhline(b.mean(),linestyle=":",alpha=.5)
    axes[1].plot([0,1],[0,1],"k--")
    axes[1].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC (one vs. rest)")
    axes[2].set(xlabel="Recall",ylabel="Precision",title="Precision-recall (one vs. rest)")
    axes[1].legend();axes[2].legend();fig.tight_layout()
    save_png(fig,out/"holdout_classification.png")
    if len(classes)==2:
        true,predicted=calibration_curve((np.asarray(y)==classes[1]).astype(int),prob[:,1],n_bins=8)
        fig,ax=plt.subplots(figsize=(5,5))
        ax.plot(predicted,true,"o-");ax.plot([0,1],[0,1],"k--")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed fraction",
            title="Holdout reliability diagram")
        save_png(fig,out/"holdout_calibration.png")
    if X.shape[1]==2 and all(pd.api.types.is_numeric_dtype(X[c]) and X[c].notna().all() for c in X):
        grid=[np.linspace(X[c].min()-.3,X[c].max()+.3,120) for c in X]
        gx,gy=np.meshgrid(*grid)
        points=pd.DataFrame({X.columns[0]:gx.ravel(),X.columns[1]:gy.ravel()})
        surface=model.predict(points).reshape(gx.shape)
        fig,ax=plt.subplots(figsize=(6,5))
        ax.contourf(gx,gy,surface,alpha=.25,levels=np.arange(len(classes)+1)-.5,cmap="viridis")
        ax.scatter(X.iloc[:,0],X.iloc[:,1],c=y,cmap="viridis",edgecolors="black",s=28)
        ax.set(xlabel=X.columns[0],ylabel=X.columns[1],title="CV-selected classifier; held-out observations")
        save_png(fig,out/"decision_regions.png")


def regression_plots(y,pred,out):
    y,pred=np.asarray(y),np.asarray(pred)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    axes[0].scatter(y,pred,alpha=.65)
    lo,hi=min(y.min(),pred.min()),max(y.max(),pred.max())
    axes[0].plot([lo,hi],[lo,hi],"k--");axes[0].set(xlabel="Observed",ylabel="Predicted",title="Holdout predictions")
    axes[1].scatter(pred,y-pred,alpha=.65);axes[1].axhline(0,color="black",linestyle="--")
    axes[1].set(xlabel="Predicted",ylabel="Observed − predicted",title="Holdout residuals")
    fig.tight_layout()
    save_png(fig,out/"holdout_regression.png")
