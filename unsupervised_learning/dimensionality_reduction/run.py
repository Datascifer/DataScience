"""Compare embeddings with neighborhood/distance preservation, not class separation."""
import argparse
from pathlib import Path
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors,kneighbors_graph
from threadpoolctl import threadpool_limits
from unsupervised_learning.common import load_data,features,prepare,SCENARIOS
from unsupervised_learning.dimensionality_reduction.models import METHODS,reducer
from unsupervised_learning.visualization.plots import embedding_plots


def preservation(X, Z, k=10):
    if not 1 <= k < len(X)/2:
        raise ValueError("Neighborhood size must be positive and less than half the sample count")
    # Query on fitted data with X=None excludes self, even with duplicate rows.
    original=NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)
    projected=NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(return_distance=False)
    overlap=np.mean([len(set(a)&set(b))/k for a,b in zip(original,projected)])
    before,after=pdist(X),pdist(Z)
    correlation=spearmanr(before,after).statistic
    return {"trustworthiness":float(trustworthiness(X,Z,n_neighbors=k)),
            "knn_overlap":float(overlap),"distance_spearman":float(correlation)}


def compare(frame, methods=None, seed=44, k=10, include_umap=True):
    X=features(frame)
    a=prepare(X); raw=prepare(X, nonnegative=True) if (X.fillna(0)>=0).all().all() else None
    selected=[name for name in METHODS if (name!="nmf" or raw is not None)
              and (name!="umap" or include_umap)] if methods is None else list(methods)
    if not selected or set(selected)-set(METHODS) or len(set(selected))!=len(selected):
        raise ValueError("Method choices must be unique and supported")
    graph=kneighbors_graph(a,n_neighbors=min(15,len(a)-1),mode='connectivity',include_self=False)
    graph_components=int(connected_components(graph,directed=False,return_labels=False))
    rows=[];embeddings={};loadings=[]
    for name in selected:
        if name=="nmf" and raw is None: raise ValueError("NMF requires nonnegative data; select nonnegative_counts")
        if name=="umap" and not include_umap: raise ValueError("UMAP explicitly disabled")
        fit_input=raw if name=="nmf" else a
        model=reducer(name,len(a),seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start=perf_counter(); z=model.fit_transform(fit_input); elapsed=perf_counter()-start
        if z.shape!=(len(a),2) or not np.isfinite(z).all(): raise ValueError(f"{name}: invalid embedding")
        embeddings[name]=z
        # Always compare against standardized-space geometry, even for NMF fitted on raw counts.
        row=dict(method=name,fit_seconds=elapsed,fit_space="raw_nonnegative" if name=="nmf" else "standardized",
                 **preservation(a,z,k),knn15_graph_components=graph_components,
                 distinct_coordinates_6dp=len(np.unique(np.round(z,6),axis=0)),
                 graph_diagnostic=("Disconnected 15-NN graph: inspect the embedding; local groups may collapse or be artificially joined."
                    if graph_components>1 and name in ("isomap","lle","umap") else ""),
                 fit_warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught)))
        if hasattr(model,"explained_variance_ratio_"): row["explained_variance_ratio_sum"]=float(model.explained_variance_ratio_.sum())
        if name=="nmf": row["nmf_reconstruction_error"]=float(model.reconstruction_err_)
        if name=="tsne": row["tsne_kl_divergence"]=float(model.kl_divergence_)
        if name=="mds": row["mds_stress"]=float(model.stress_)
        rows.append(row)
        if name in ("pca","truncated_svd","ica","nmf"):
            for i,component in enumerate(model.components_):
                loadings.extend(dict(method=name,component=i+1,feature=col,weight=float(weight))
                                for col,weight in zip(X.columns,component))
    return pd.DataFrame(rows),embeddings,pd.DataFrame(loadings,columns=["method","component","feature","weight"])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",choices=SCENARIOS,default="high_dimensional")
    p.add_argument("--input",type=Path)
    p.add_argument("--methods",nargs="+",choices=METHODS)
    p.add_argument("--no-umap",action="store_true")
    p.add_argument("--neighbors",type=int,default=10)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_iv/embeddings"))
    args=p.parse_args(argv)
    frame=load_data(args.scenario,args.input);out=args.output_dir/args.scenario;out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        board,embeddings,loadings=compare(frame,args.methods,args.seed,args.neighbors,not args.no_umap)
        board.to_csv(out/"embedding_metrics.csv",index=False)
        loadings.to_csv(out/"component_weights.csv",index=False)
        meta=frame[[c for c in ("row_id","reference_label","latent_coordinate") if c in frame]].copy()
        if "row_id" not in meta: meta["row_id"]=np.arange(len(frame))
        parts=[meta.assign(method=name,embedding_1=z[:,0],embedding_2=z[:,1]) for name,z in embeddings.items()]
        pd.concat(parts,ignore_index=True).to_csv(out/"embeddings.csv",index=False)
        embedding_plots(embeddings,frame,board,out)
    print(board[["method","fit_space","trustworthiness","knn_overlap","distance_spearman"]].to_string(index=False))


if __name__=="__main__":
    main()
