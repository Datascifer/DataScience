source("platform_lab/roc.R")
y <- c(TRUE,FALSE,TRUE,FALSE)
s <- c(.9,.9,.5,.2)
a <- roc_points(y,s)
stopifnot(identical(a,roc_points(rev(y),rev(s))),
          identical(a$fpr,c(0,.5,.5,1)),identical(a$tpr,c(0,.5,1,1)),
          nrow(roc_points(y,rep(1,4)))==2,
          inherits(try(roc_points(!s,s),silent=TRUE),"try-error"))
cat("ROC ties and invalid inputs passed\n")
