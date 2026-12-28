# Cross-check the standard 3 x 3 x 2 release matrix using base R.
root <- commandArgs(trailingOnly=TRUE)[1]
s <- read.csv(file.path(root,"samples.csv"))
d <- read.csv(file.path(root,"summary.csv"))
key <- function(x) with(x,paste(model,batch,mode,device))
expected <- expand.grid(model=c("dense","resnet","vit"),batch=c(1,32,128),
                        mode=c("train","inference"),device=basename(root))
stopifnot(nrow(d)==18, nrow(s)==900, setequal(key(d),key(expected)),
          all(is.finite(s$ms)),all(s$ms>0),all(is.finite(d$max_abs_error)))
for (i in seq_len(nrow(d))) {
  part <- s[key(s)==key(d)[i],]
  stopifnot(identical(sort(part$iteration),1:50))
  reference <- c(median(part$ms),unname(quantile(part$ms,.95,type=7)),
                 1000*d$batch[i]/mean(part$ms))
  actual <- c(d$median_ms[i],d$p95_ms[i],d$items_per_s[i])
  stopifnot(isTRUE(all.equal(reference,actual,tolerance=1e-10)))
}
if (basename(root)=="cuda") stopifnot(all(d$peak_allocated_bytes>0))
if (basename(root)=="cpu") stopifnot(all(is.na(d$peak_allocated_bytes)))
png(file.path(root,"latency.png"),width=1400,height=740,res=140)
par(mfrow=c(1,2),mar=c(4.5,4.5,3,1))
colors <- c(dense="#007A79",resnet="#BA5100",vit="#5445AC")
for (op in c("inference","train")) {
  part <- d[d$mode==op,]
  plot(NA,xlim=c(0.8,155),ylim=range(part$median_ms,part$p95_ms)*c(.7,1.4),
       log="xy",xaxt="n",xlab="Batch size",ylab="Batch latency (ms)",
       main=paste(toupper(basename(root)),op))
  axis(1,at=c(1,32,128))
  for (name in names(colors)) {
    m <- part[part$model==name,]
    lines(m$batch,m$median_ms,type="b",pch=16,col=colors[name],lwd=2)
    lines(m$batch,m$p95_ms,lty=2,col=colors[name])
  }
  legend("topleft",legend=c(names(colors),"median","p95"),col=c(colors,"black","black"),
         lty=c(1,1,1,1,2),cex=.72,bty="n")
}
invisible(dev.off())
cat("R verified 900 samples and 18 summaries\n")
