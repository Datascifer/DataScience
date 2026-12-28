source("probability/r_helpers.R")
df <- read_phase_ii("inference")
out <- phase_ii_dir("inference")
a <- subset(df, group == "A")$measurement
b <- subset(df, group == "B")$measurement
tests <- list(
  one_sample_t = t.test(a, mu = 0),
  welch_t = t.test(a,b,var.equal = FALSE),
  paired_t = t.test(df$after,df$before,paired = TRUE),
  mann_whitney = wilcox.test(a,b,exact = FALSE, correct = TRUE),
  kruskal_wallis = kruskal.test(measurement ~ group,data = df),
  chi_square = chisq.test(table(df$group,df$outcome),correct = FALSE)
)
results <- do.call(rbind,lapply(names(tests),function(name) {
  test <- tests[[name]]
  ci <- if(is.null(test$conf.int)) c(NA,NA) else as.numeric(test$conf.int)
  data.frame(test = name,statistic = unname(test$statistic),p_value = test$p.value,
             ci_lower = ci[1],ci_upper = ci[2])
}))
anova <- summary(aov(measurement ~ group,data = df))[[1]]
results <- rbind(results, data.frame(test = "one_way_anova",
  statistic = anova[1,"F value"],p_value = anova[1,"Pr(>F)"],ci_lower = NA,ci_upper = NA))
write.csv(results,file.path(out,"hypothesis_tests.csv"),row.names = FALSE)
pairwise <- pairwise.t.test(df$measurement,df$group,p.adjust.method = "holm",pool.sd = FALSE)
write.csv(pairwise$p.value,file.path(out,"pairwise_welch_holm.csv"))
p <- ggplot(df,aes(group,measurement)) + geom_boxplot() +
  labs(title = "Independent group comparisons") + theme_minimal()
save_plot(p,file.path(out,"ggplot2_independent_groups.png"))
p <- ggplot(df,aes(after-before)) + geom_histogram(bins = 22) +
  geom_vline(xintercept = 0,linetype = "dashed") +
  labs(title = "Paired changes",x = "After minus before") + theme_minimal()
save_plot(p,file.path(out,"ggplot2_paired_changes.png"))
