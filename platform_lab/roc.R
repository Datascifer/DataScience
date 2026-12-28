# Move every tied score across the decision threshold at the same time.
roc_points <- function(positive,score) {
  stopifnot(is.logical(positive),length(positive)==length(score),
            !anyNA(positive),all(is.finite(score)),any(positive),any(!positive))
  ix <- order(score,decreasing=TRUE)
  ends <- !duplicated(score[ix],fromLast=TRUE)
  data.frame(fpr=c(0,cumsum(!positive[ix])[ends]/sum(!positive)),
             tpr=c(0,cumsum(positive[ix])[ends]/sum(positive)))
}
