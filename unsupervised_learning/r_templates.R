# Rscript unsupervised_learning/r_templates.R moons 2
# Numeric fixtures; available optional packages are recorded instead of silently substituted.
source("visualization/r_helpers.R")
args <- commandArgs(trailingOnly=TRUE)
scenario <- if(length(args)>0) args[1] else "moons"
k <- if(length(args)>1) as.integer(args[2]) else 3L
stopifnot(k>=2)
df <- read.csv(file.path("data","synthetic","phase_iv",paste0(scenario,".csv")))
cols <- grep("^x[0-9]+$",names(df),value=TRUE)
stopifnot(length(cols)>=2)
raw <- as.matrix(df[,cols,drop=FALSE])
for(j in seq_len(ncol(raw))) raw[is.na(raw[,j]),j] <- median(raw[,j],na.rm=TRUE)
X <- scale(raw)
stopifnot(all(is.finite(X)))
set.seed(44)
out <- scenario_dir(file.path("phase_iv",scenario))
packages <- c("dbscan","mclust","kernlab","Rtsne","uwot","fastICA","NMF")
available <- setNames(vapply(packages,requireNamespace,logical(1),quietly=TRUE),packages)
write.csv(data.frame(package=packages,available=available),file.path(out,"optional_packages.csv"),row.names=FALSE)
assignments <- list(kmeans=kmeans(X,centers=k,nstart=10)$cluster,
  ward=cutree(hclust(dist(X),method="ward.D2"),k),
  average_linkage=cutree(hclust(dist(X),method="average"),k),
  complete_linkage=cutree(hclust(dist(X),method="complete"),k))
if(available["dbscan"]) {
  noise <- function(z) ifelse(z==0,-1L,z)
  assignments$dbscan <- noise(dbscan::dbscan(X,eps=.30,minPts=5)$cluster)
  assignments$hdbscan <- noise(dbscan::hdbscan(X,minPts=12)$cluster)
  op <- dbscan::optics(X,minPts=5)
  assignments$optics <- noise(dbscan::extractDBSCAN(op,eps_cl=.30)$cluster)
}
if(available["mclust"]) assignments$gaussian_mixture <- mclust::Mclust(X,G=k,verbose=FALSE)$classification
if(available["kernlab"]) assignments$spectral <- as.integer(kernlab::specc(X,centers=k))
reference <- if("reference_label" %in% names(df)) df$reference_label else NULL
# All-row ARI with noise as a label, and assigned-only silhouette with coverage.
ari <- function(a,b) {
  tab <- table(a,b)
  choose2 <- function(x) x*(x-1)/2
  pairs <- choose2(length(a))
  if(pairs==0) return(NA_real_)
  x <- sum(choose2(tab)); row <- sum(choose2(rowSums(tab))); col <- sum(choose2(colSums(tab)))
  expected <- row*col/pairs; denom <- (row+col)/2-expected
  if(abs(denom)<1e-12) return(1)
  (x-expected)/denom
}
metrics <- do.call(rbind,lapply(names(assignments),function(name) {
  z <- assignments[[name]]
  keep <- z>=0; classes <- length(unique(z[keep]))
  sil <- NA_real_
  if(classes>=2 && classes<sum(keep) && requireNamespace("cluster",quietly=TRUE))
    sil <- mean(cluster::silhouette(as.integer(factor(z[keep])),dist(X[keep,,drop=FALSE]))[,3])
  data.frame(model=name,n_clusters=classes,coverage=mean(keep),silhouette=sil,
             ari_all=if(is.null(reference)) NA_real_ else ari(reference,z))
}))
write.csv(metrics,file.path(out,"cluster_metrics.csv"),row.names=FALSE)
write.csv(data.frame(row_id=df$row_id,assignments),file.path(out,"assignments.csv"),row.names=FALSE)
display <- if(ncol(X)==2) X else prcomp(X)$x[,1:2]
long <- do.call(rbind,lapply(names(assignments),function(name) data.frame(
  model=name,display_1=display[,1],display_2=display[,2],cluster=factor(assignments[[name]]))))
p <- ggplot(long,aes(display_1,display_2,color=cluster))+geom_point(alpha=.7,size=1.5)+
  facet_wrap(~model,scales="fixed")+theme_minimal()+labs(title="Cluster comparison (2D display, fit in original feature space)")
save_plot(p,file.path(out,"clustering.png"),width=13,height=9)
# Embeddings. NMF requires nonnegative, unscaled data; no arbitrary shift.
emb <- list(pca=prcomp(X)$x[,1:2],truncated_svd=svd(X,nu=2,nv=0)$u %*% diag(svd(X,nu=0,nv=0)$d[1:2]),
            mds=cmdscale(dist(X),k=2))
if(available["Rtsne"]) emb$tsne <- Rtsne::Rtsne(X,dims=2,perplexity=min(30,floor((nrow(X)-1)/3)),
                                             check_duplicates=FALSE,pca=FALSE,verbose=FALSE)$Y
if(available["uwot"]) emb$umap <- uwot::umap(X,n_components=2,n_neighbors=15,n_threads=1)
if(available["fastICA"]) emb$ica <- fastICA::fastICA(X,n.comp=2)$S
if(available["NMF"] && all(raw>=0)) emb$nmf <- t(coef(NMF::nmf(t(raw),rank=2,nrun=1,seed=44)))
points <- do.call(rbind,lapply(names(emb),function(name) data.frame(method=name,row_id=df$row_id,
  dim1=emb[[name]][,1],dim2=emb[[name]][,2],reference=if(is.null(reference)) "not labelled" else as.character(reference))))
write.csv(points,file.path(out,"embeddings.csv"),row.names=FALSE)
p <- ggplot(points,aes(dim1,dim2,color=reference))+geom_point(alpha=.65,size=1.5)+
  facet_wrap(~method,scales="free")+theme_minimal()+labs(title="Representation comparison; reference colors after fitting")
save_plot(p,file.path(out,"embeddings.png"),width=12,height=8)
