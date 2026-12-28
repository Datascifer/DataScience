root <- "outputs/research-ci"
files <- list.files(root, pattern="^scatter.csv$", recursive=TRUE,full.names=TRUE)
stopifnot(length(files)==10)
png(file.path(dirname(root),"research-r.png"),width=1350,height=2000)
par(mfrow=c(5,2))
for (path in files) {
  x <- read.csv(path,check.names=FALSE)
  stopifnot(ncol(x)==3, nrow(x)>0, all(is.finite(as.matrix(x))))
  plot(x[[1]],x[[2]],xlab=names(x)[1],ylab=names(x)[2],main=basename(dirname(path)),pch=16,col="steelblue")
}
invisible(dev.off())
paired <- read.csv(file.path(root,"xx_reproduce","paired.csv"))
stopifnot(nrow(paired)==30,mean(paired$quadratic)<mean(paired$linear))
u <- cumprod(rep(.99,100))
stopifnot(abs(tail(u,1)-exp(-1))<.003)
