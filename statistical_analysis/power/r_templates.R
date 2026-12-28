source("probability/r_helpers.R")
out <- phase_ii_dir("power")
effects <- c(.2,.5,.8)
rows <- do.call(rbind,lapply(effects,function(d) {
  # Standardize the population SD to one; delta is Cohen's d.
  result <- power.t.test(delta = d,sd = 1,sig.level = .05,power = .8,
                         type = "two.sample",alternative = "two.sided",strict = TRUE)
  n <- ceiling(result$n)
  achieved <- power.t.test(n = n,delta = d,sd = 1,sig.level = .05,
                           type = "two.sample",alternative = "two.sided",strict = TRUE)$power
  data.frame(effect_size = d,n_per_group = n,total_n = 2*n,achieved_power = achieved)
}))
write.csv(rows,file.path(out,"required_sample_sizes.csv"),row.names = FALSE)
curves <- do.call(rbind,lapply(effects,function(d) {
  n <- seq(10,400,by = 5)
  data.frame(effect_size = factor(d),n_per_group = n,power = sapply(n,function(size)
    power.t.test(n = size,delta = d,sd = 1,sig.level = .05,type = "two.sample",
                 alternative = "two.sided",strict = TRUE)$power))
}))
p <- ggplot(curves,aes(n_per_group,power,color = effect_size)) + geom_line() +
  geom_hline(yintercept = .8,linetype = "dashed") +
  labs(title = "Prospective two-sample t-test power",color = "Cohen d") + theme_minimal()
save_plot(p,file.path(out,"ggplot2_prospective_power.png"))
