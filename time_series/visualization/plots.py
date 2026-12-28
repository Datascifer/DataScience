"""Matplotlib/Seaborn diagnostics and standalone Plotly forecast/event plots."""
from visualization.common import save_png,save_html
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf


def forecast_plots(frame,board,folds,cv,holdout,out):
    winner=holdout.model.iloc[0]
    fig,axes=plt.subplots(2,1,figsize=(11,7),gridspec_kw={"height_ratios":[2,1]})
    history=frame[frame.timestamp<=holdout.origin.iloc[0]].iloc[-100:]
    axes[0].plot(history.timestamp,history.target,label="History",color="#64748b")
    axes[0].plot(holdout.timestamp,holdout.actual,"o-",label="Holdout actual",color="#222")
    axes[0].plot(holdout.timestamp,holdout.prediction,"o-",label=winner,color="#157a9c")
    if holdout.lower_95.notna().all():axes[0].fill_between(holdout.timestamp,holdout.lower_95,holdout.upper_95,alpha=.22,label="Native 95% prediction interval")
    axes[0].axvline(holdout.origin.iloc[0],color="gray",linestyle=":")
    axes[0].set(title=f"Selected forecast: {winner}",ylabel="Target");axes[0].legend()
    errors=holdout.actual-holdout.prediction
    axes[1].plot(holdout.timestamp,errors,"o-",color="#cf684d");axes[1].axhline(0,color="gray");axes[1].set(title="Holdout forecast errors",ylabel="Actual − prediction")
    # Independent date spans: retain readable dates on both history and error panels.
    for ax in axes:
        locator=mdates.AutoDateLocator(minticks=4,maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.tight_layout();save_png(fig,out/"holdout_forecast.png")
    fig,axes=plt.subplots(1,2,figsize=(13,max(4,len(board)*.42)))
    order=board.sort_values("cv_mae")
    bars=axes[0].barh(order.model,order.cv_mae,color="#287e9e")
    axes[0].bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
    axes[0].invert_yaxis();axes[0].set(title="Training-only temporal CV",xlabel="Mean fold MAE",xlim=(0,max(.1,float(order.cv_mae.max())*1.15)))
    pivot=folds.pivot(index="model",columns="fold",values="mae").reindex(order.model)
    sns.heatmap(pivot,annot=True,fmt=".2f",cmap="YlGnBu",ax=axes[1]);axes[1].set(title="MAE by validation fold",xlabel="Fold",ylabel="")
    fig.tight_layout();save_png(fig,out/"backtest_comparison.png")
    fig,ax=plt.subplots(figsize=(11,4.5))
    recent=cv[cv.model==winner]
    ax.plot(frame.timestamp,frame.target,label="Observed",color="#cbd5e1")
    for fold,p in recent.groupby("fold"):
        ax.plot(p.timestamp,p.prediction,"o-",ms=3,label=f"Fold {fold}")
        ax.axvline(p.origin.iloc[0],linestyle=":",alpha=.45,color="gray")
    ax.axvspan(holdout.timestamp.iloc[0],holdout.timestamp.iloc[-1],alpha=.12,color="red",label="Final holdout")
    ax.set(title=f"Chronological backtest: {winner}",ylabel="Target");ax.legend(ncol=3)
    fig.tight_layout();save_png(fig,out/"backtest_origins.png")
    fig=go.Figure(go.Scatter(x=history.timestamp,y=history.target,name="History"))
    fig.add_scatter(x=holdout.timestamp,y=holdout.actual,name="Holdout actual")
    if holdout.lower_95.notna().all():
        fig.add_scatter(x=holdout.timestamp,y=holdout.upper_95,line=dict(width=0),showlegend=False)
        fig.add_scatter(x=holdout.timestamp,y=holdout.lower_95,line=dict(width=0),fill="tonexty",name="95% interval")
    fig.add_scatter(x=holdout.timestamp,y=holdout.prediction,name=f"Forecast: {winner}")
    fig.update_layout(title="Out-of-sample forecast",yaxis_title="Target");save_html(fig,out/"interactive_forecast.html")


def anomaly_plots(frame,points,cutoff,out):
    names=points.model.unique();fig,axes=plt.subplots(len(names),1,figsize=(11,3*len(names)),sharex=True,squeeze=False)
    for ax,name in zip(axes.ravel(),names):
        p=points[points.model==name];ax.plot(frame.timestamp,frame.target,color="#7c8c9a",lw=1)
        if "reference_event" in p:
            truth=p[p.reference_event==1];ax.scatter(truth.timestamp,truth.target,marker="o",facecolors="none",edgecolors="#12715b",s=70,label="Reference event")
        flagged=p[p.flag==1];ax.scatter(flagged.timestamp,flagged.target,c="#c24138",marker="x",s=45,label="Flag")
        ax.axvline(frame.timestamp.iloc[cutoff],linestyle=":",color="black");ax.set(title=name,ylabel="Target");ax.legend(loc="upper left")
    fig.tight_layout();save_png(fig,out/"anomaly_comparison.png")
    fig=px.line(points,x="timestamp",y="anomaly_score",facet_row="model",color="model",title="Causal anomaly scores; method-specific scales")
    fig.update_yaxes(matches=None);save_html(fig,out/"interactive_anomaly_scores.html")


def change_plots(frame,points,out):
    fig,ax=plt.subplots(figsize=(11,4.5));ax.plot(frame.timestamp,frame.target,lw=1,color="#64748b",label="Observed")
    if "change_point" in frame:
        for i,t in enumerate(frame.loc[frame.change_point==1,"timestamp"]):
            ax.axvline(t,color="#333",linestyle="--",label="Reference" if not i else None)
    for j,(model,group) in enumerate(points.groupby("model")):
        for i,t in enumerate(group.timestamp):ax.axvline(t,color=["#c24138","#147d9c"][j%2],linestyle=":",label=model if not i else None)
    ax.set(title="Retrospective structural breaks (not online detection)",ylabel="Target");ax.legend()
    fig.tight_layout();save_png(fig,out/"change_points.png")


def volatility_plots(frame,points,out):
    fig,ax=plt.subplots(figsize=(11,4.5))
    subset=points.drop_duplicates("timestamp")
    ax.scatter(subset.timestamp,subset.squared_observation,alpha=.35,label="Squared observation",color="gray")
    if "true_variance" in subset:ax.plot(subset.timestamp,subset.true_variance,linestyle="--",color="black",label="Synthetic true variance")
    for name,p in points.groupby("model"):ax.plot(p.timestamp,p.variance,label=name)
    ax.set(title="One-step-ahead conditional variance forecasts",ylabel="Variance");ax.legend(ncol=2)
    fig.tight_layout();save_png(fig,out/"volatility_forecasts.png")
    fig=px.line(points,x="timestamp",y="variance",color="model",title="Rolling one-step variance forecasts")
    save_html(fig,out/"interactive_variance.html")


def diagnostic_plots(frame,components,out):
    fig,axes=plt.subplots(4,1,figsize=(11,8),sharex=True)
    for ax,col in zip(axes,["observed","trend","seasonal","residual"]):
        ax.plot(components.timestamp,components[col]);ax.set_ylabel(col)
    fig.suptitle("Retrospective STL decomposition (not used as forecast features)");fig.tight_layout();save_png(fig,out/"stl.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    lags=min(35,len(frame)//2-1)
    plot_acf(frame.target,lags=lags,ax=axes[0]);plot_pacf(frame.target,lags=lags,method="ywm",ax=axes[1])
    fig.tight_layout();save_png(fig,out/"acf_pacf.png")
