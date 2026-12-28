source("probability/r_helpers.R")
df <- read_phase_ii("joint_gaussian")
out <- phase_ii_dir("descriptive")
summary <- data.frame(
  variable = names(df), n = sapply(df, function(x) sum(!is.na(x))),
  mean = sapply(df, mean), median = sapply(df, median),
  variance = sapply(df, var), sd = sapply(df, sd),
  q25 = sapply(df, quantile, probs = .25), q75 = sapply(df, quantile, probs = .75)
)
write.csv(summary, file.path(out,"descriptive_summary.csv"), row.names = FALSE)
write.csv(cov(df), file.path(out,"covariance.csv"))
write.csv(cor(df), file.path(out,"pearson_correlation.csv"))
write.csv(cor(df, method = "spearman"), file.path(out,"spearman_correlation.csv"))
cors <- as.data.frame(as.table(cor(df)))
names(cors) <- c("x","y","r")
p <- ggplot(cors, aes(x,y,fill = r)) + geom_tile() +
  geom_text(aes(label = sprintf("%.2f",r))) +
  scale_fill_gradient2(low = "steelblue", high = "firebrick", limits = c(-1,1)) +
  coord_equal() + labs(title = "Pearson correlation") + theme_minimal()
save_plot(p,file.path(out,"ggplot2_correlations.png"))
