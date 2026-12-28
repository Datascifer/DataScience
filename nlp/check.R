# Independent verification for default extractive CI run
d <- read.csv("outputs/viii/results.csv", stringsAsFactors=FALSE)
known <- nzchar(d$key)
stopifnot(nrow(d)==84, sum(known)==72, !anyDuplicated(d$query))
stopifnot(all(d$prediction==d$answer), all(d$citation==d$key))
stopifnot(all(d$rr[known]==1), all(d$rr[!known]==0))
print(colMeans(d[known,c("raw_rr","rr")]))
png("outputs/viii/ranks.png")
barplot(colMeans(d[known,c("raw_rr","rr")]),names.arg=c("Vector","Hybrid"),
        ylim=c(0,1.05),ylab="MRR@10",main="Answerable catalogue questions")
invisible(dev.off())
