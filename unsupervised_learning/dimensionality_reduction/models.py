"""Linear, factorization and nonlinear two-dimensional representation templates."""
import inspect
import numpy as np
from sklearn.decomposition import PCA,TruncatedSVD,FastICA,NMF,KernelPCA
from sklearn.manifold import TSNE,Isomap,LocallyLinearEmbedding,MDS
from sklearn.random_projection import GaussianRandomProjection

METHODS=("pca","truncated_svd","ica","nmf","kernel_pca","tsne","umap","isomap","lle","mds","random_projection")


def reducer(name, n, seed=44):
    if name=="pca": return PCA(n_components=2,random_state=seed)
    if name=="truncated_svd": return TruncatedSVD(n_components=2,random_state=seed)
    if name=="ica": return FastICA(n_components=2,whiten="unit-variance",random_state=seed,max_iter=1000)
    if name=="nmf": return NMF(n_components=2,init="nndsvda",random_state=seed,max_iter=1500)
    if name=="kernel_pca": return KernelPCA(n_components=2,kernel="rbf",gamma=.5,random_state=seed)
    if name=="tsne":
        # sklearn renamed n_iter to max_iter in 1.5.
        param="max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
        return TSNE(n_components=2,perplexity=min(30,(n-1)/3),init="pca",learning_rate="auto",
                    random_state=seed,n_jobs=1,**{param:750})
    if name=="umap":
        from umap import UMAP
        return UMAP(n_components=2,n_neighbors=min(15,n-1),min_dist=.1,random_state=seed,n_jobs=1)
    if name=="isomap": return Isomap(n_components=2,n_neighbors=min(15,n-1),n_jobs=1)
    if name=="lle": return LocallyLinearEmbedding(n_components=2,n_neighbors=min(15,n-1),random_state=seed,n_jobs=1)
    if name=="mds":
        kwargs={"n_components":2,"n_init":2,"max_iter":200,"random_state":seed,"n_jobs":1}
        # sklearn 1.8 migrates the metric flag to metric_mds and metric to distance specification.
        if "metric_mds" in inspect.signature(MDS).parameters: kwargs["metric_mds"]=True
        return MDS(**kwargs)
    if name=="random_projection": return GaussianRandomProjection(n_components=2,random_state=seed)
    raise ValueError(f"Unknown reducer: {name}")
