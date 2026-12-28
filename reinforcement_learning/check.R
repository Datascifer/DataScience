# Independent base R checks for the default three-seed run
root <- "outputs/ix"
summary_table <- read.csv(file.path(root,"summary.csv"))
stopifnot(nrow(summary_table)==26, all(is.finite(summary_table$mean)),
          all(summary_table$sd >= 0))
score <- function(name) summary_table$mean[summary_table$task=="courier" & summary_table$agent==name]
stopifnot(abs(score("optimal")-score("learned_model")) < 1e-8,
          score("optimal") > score("always_left"))
for (seed in c(11,23,42)) {
  folder <- file.path(root,as.character(seed))
  logs <- read.csv(file.path(folder,"offline.csv"))
  stopifnot(nrow(logs)==400, sum(logs$terminal)==80,
            all(table(logs$state,logs$action)>0),
            all(logs$terminal==(logs$next_state==10)))
  a <- read.csv(file.path(folder,"cooperative.csv"))
  b <- read.csv(file.path(folder,"competitive.csv"))
  stopifnot(all(a$reward_a==a$reward_b), all(b$reward_a == -b$reward_b))
}
png(file.path(root,"returns.png"),width=900,height=550)
par(mar=c(5,11,3,1))
courier <- subset(summary_table,task=="courier")
barplot(courier$mean,names.arg=courier$agent,horiz=TRUE,las=1,
        xlab="Mean discounted return",main="Courier policies across three training seeds")
invisible(dev.off())
