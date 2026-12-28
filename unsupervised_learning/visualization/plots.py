"""Static and offline interactive diagnostics; color labels never inform fitting."""
from visualization.common import save_png, save_html
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.decomposition import PCA


def projection(X, components=2):
    if X.shape[1] == components:
        return X.copy()
    return PCA(n_components=min(components,X.shape[1]), random_state=44).fit_transform(X)


def scatter(ax, xy, labels, title, cbar=False):
    if labels is None:
        ax.scatter(xy[:,0], xy[:,1], s=15, color="#33658a", alpha=.75)
    else:
        labels = np.asarray(labels)
        if np.issubdtype(labels.dtype,np.floating):
            obj = ax.scatter(xy[:,0],xy[:,1], c=labels, cmap="viridis",s=16)
            if cbar: ax.figure.colorbar(obj,ax=ax,shrink=.75,label="Latent coordinate")
        else:
            palette=sns.color_palette("husl",n_colors=max(1,len(np.unique(labels[labels>=0]))))
            colors=dict(zip(np.unique(labels[labels>=0]),palette))
            for label in np.unique(labels):
                keep = labels==label
                ax.scatter(xy[keep,0],xy[keep,1], s=16, alpha=.8,
                           color="gray" if label == -1 else colors[label], marker="x" if label == -1 else "o",
                           label="Noise" if label == -1 else str(label))
            if len(np.unique(labels)) <= 6:
                ax.legend(fontsize=7,loc="best",frameon=False,ncol=2)
    ax.set(title=title,xlabel="Display 1",ylabel="Display 2")


def cluster_plots(X, frame, assignments, board, out):
    xy = projection(X)
    names = list(assignments)
    panels = len(names)+1 if "reference_label" in frame or "latent_coordinate" in frame else len(names)
    cols=min(4,panels); rows=(panels+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4.1*cols,3.6*rows),squeeze=False)
    axes=axes.ravel()
    idx=0
    if "reference_label" in frame:
        scatter(axes[0],xy,frame.reference_label.to_numpy(),"Reference (not fitted)");idx=1
    elif "latent_coordinate" in frame:
        scatter(axes[0],xy,frame.latent_coordinate.to_numpy(dtype=float),"Continuous reference",True);idx=1
    for i,name in enumerate(names,idx):
        scatter(axes[i],xy,assignments[name],name.replace("_"," ").title())
    for ax in axes[panels:]: ax.axis("off")
    fig.suptitle("Clustering fitted in original standardized feature space; displayed in "+("2D features" if X.shape[1]==2 else "2D PCA"))
    fig.tight_layout();save_png(fig,out/"cluster_comparison.png")

    fig,axes=plt.subplots(1,2,figsize=(13,max(5,.35*len(names))))
    display=board.set_index("model")[["coverage","silhouette","ari_all","ari_reference_inliers"]]
    display.columns=["Coverage","Silhouette","ARI all","ARI inliers"]
    sns.heatmap(display,annot=True,fmt=".2f",vmin=-1,vmax=1,cmap="vlag",mask=display.isna(),ax=axes[0])
    axes[0].set(title="Scores (blank = undefined / no reference)",xlabel="",ylabel="")
    # Align on method rows instead of crowding labels around overlapping scatter points.
    y=np.arange(len(board))
    axes[1].scatter(board.coverage,y-.11,s=36,marker="o",label="Coverage",color="#247ba0")
    axes[1].scatter(board.silhouette,y+.11,s=38,marker="D",label="Assigned-only silhouette",color="#e07a5f")
    axes[1].set_yticks(y,board.model)
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Metric value",ylabel="",title="Separation vs. coverage by method",xlim=(-1.05,1.05))
    axes[1].axvline(0,color="gray",linewidth=.7)
    axes[1].grid(axis="x",alpha=.25)
    axes[1].legend(loc="lower left",bbox_to_anchor=(0,1.02),ncol=2,fontsize=8,frameon=False)
    axes[1].set_title("Separation vs. coverage by method",pad=33)
    fig.tight_layout();save_png(fig,out/"cluster_metrics.png")
    # One trace per method, with a dropdown rather than animation of changing cluster sets.
    # Each model uses its own nominal labels (cluster numbers are not aligned across models).
    from plotly.colors import qualitative
    ids=frame["row_id"].to_numpy() if "row_id" in frame else np.arange(len(X))
    def interactive(coords):
        is3=coords.shape[1]==3
        fig=go.Figure()
        for i,(name,labels) in enumerate(assignments.items()):
            palette=qualitative.Dark24
            colors=["#808080" if label<0 else palette[int(label)%len(palette)] for label in labels]
            info=np.column_stack([ids,labels])
            kwargs=dict(x=coords[:,0],y=coords[:,1],mode="markers",name=name,visible=i==0,
                        marker=dict(color=colors,size=5 if is3 else 8),
                        customdata=info,hovertemplate="Row %{customdata[0]}<br>Cluster %{customdata[1]}<extra></extra>")
            trace=go.Scatter3d(z=coords[:,2],**kwargs) if is3 else go.Scattergl(**kwargs)
            fig.add_trace(trace)
        buttons=[dict(label=name,method="update",args=[{"visible":[i==j for j in range(len(names))]},
                  {"title":f"{name}: projected assignments (gray = noise; -1)"}]) for i,name in enumerate(names)]
        fig.update_layout(title=f"{names[0]}: projected assignments (gray = noise; -1)",
                          updatemenus=[dict(buttons=buttons,direction="down",x=0,y=1.14)],
                          margin=dict(t=115),showlegend=False)
        if is3: fig.update_layout(scene=dict(xaxis_title="Display 1",yaxis_title="Display 2",zaxis_title="Display 3"))
        else: fig.update_layout(xaxis_title="Display 1",yaxis_title="Display 2")
        return fig
    save_html(interactive(xy),out/"interactive_clusters.html")
    if X.shape[1]>=3:
        save_html(interactive(projection(X,3)),out/"interactive_clusters_3d.html")
    fig,ax=plt.subplots(figsize=(10,4))
    dendrogram(linkage(X,method="ward"),truncate_mode="lastp",p=min(25,len(X)),ax=ax,show_leaf_counts=True)
    ax.set(title="Ward hierarchy (truncated display)",xlabel="Leaves / merged-group sizes",ylabel="Linkage distance")
    fig.tight_layout();save_png(fig,out/"ward_dendrogram.png")


def embedding_plots(embeddings, frame, board, out):
    n=len(embeddings); cols=min(4,n); rows=(n+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4.1*cols,3.7*rows),squeeze=False)
    axes=axes.ravel()
    labels=frame.reference_label.to_numpy() if "reference_label" in frame else (
        frame.latent_coordinate.to_numpy(dtype=float) if "latent_coordinate" in frame else None)
    for ax,(name,xy) in zip(axes,embeddings.items()):
        scatter(ax,xy,labels,name.replace("_"," ").title(),True)
    for ax in axes[n:]: ax.axis("off")
    fig.suptitle("Two-dimensional embeddings; reference colors applied only after fitting")
    fig.tight_layout();save_png(fig,out/"embedding_comparison.png")
    fig,ax=plt.subplots(figsize=(9,max(4,.42*n)))
    table=board.set_index("method")[["trustworthiness","knn_overlap","distance_spearman"]]
    sns.heatmap(table,annot=True,fmt=".3f",vmin=-1,vmax=1,cmap="vlag",mask=table.isna(),ax=ax)
    ax.set(title="Neighborhood and distance preservation",xlabel="",ylabel="")
    fig.tight_layout();save_png(fig,out/"embedding_metrics.png")
    long=[]
    for name,xy in embeddings.items():
        d=pd.DataFrame({"embedding_1":xy[:,0],"embedding_2":xy[:,1],"method":name,
                        "row_id":frame["row_id"] if "row_id" in frame else np.arange(len(frame))})
        if labels is not None: d["reference"]=labels.astype(str) if "reference_label" in frame else labels
        long.append(d)
    combined=pd.concat(long,ignore_index=True)
    # Separate panels avoid a fixed animation axis suppressing methods with different scales.
    fig=px.scatter(combined,x="embedding_1",y="embedding_2",color="reference" if labels is not None else None,
                   facet_col="method",facet_col_wrap=3,hover_data=["row_id"],
                   title="Interactive embeddings (independent axis scales)",
                   height=max(450,330*((n+2)//3)))
    fig.update_xaxes(matches=None);fig.update_yaxes(matches=None)
    save_html(fig,out/"interactive_embeddings.html")


def sensitivity_plot(sweep, summary, out):
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,(name,table) in zip(axes.ravel(),sweep.groupby("model",sort=False)):
        ax.plot(table.value,table.coverage,"o-",label="Coverage")
        ax.plot(table.value,table.silhouette,"s-",label="Silhouette")
        ax.set(title=name,xlabel=table.parameter.iloc[0],ylim=(-1.05,1.05))
        ax.legend()
    fig.tight_layout();save_png(fig,out/"parameter_sensitivity.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    km=sweep[sweep.model=="kmeans"]
    gm=sweep[sweep.model=="gaussian_mixture"]
    axes[0].plot(km.value,km.inertia,"o-");axes[0].set(title="K-means elbow (not automatic selection)",xlabel="k",ylabel="Inertia")
    axes[1].plot(gm.value,gm.gmm_aic,"o-",label="AIC")
    axes[1].plot(gm.value,gm.gmm_bic,"s-",label="BIC")
    axes[1].set(title="GMM information criteria (same data)",xlabel="Components",ylabel="Criterion (lower is better)")
    axes[1].legend()
    fig.tight_layout();save_png(fig,out/"cluster_count_diagnostics.png")
    fig,ax=plt.subplots(figsize=(9,max(4,.5*len(summary))))
    table=summary.set_index("model")[["mean_ari_all","mean_joint_coverage","mean_ari_joint_assigned"]]
    sns.heatmap(table,annot=True,fmt=".2f",vmin=-1,vmax=1,cmap="vlag",mask=table.isna(),ax=ax)
    ax.set(title="Repeated overlapping subsamples (blank = degenerate)",xlabel="",ylabel="")
    fig.tight_layout();save_png(fig,out/"stability_comparison.png")
