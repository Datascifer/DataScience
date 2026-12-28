source("probability/r_helpers.R")
df <- read_phase_ii("distributions")
out <- phase_ii_dir("sampling")
set.seed(43)
sizes <- c(1,5,30,100)
means <- do.call(rbind, lapply(sizes, function(n) {
  values <- replicate(3000, sqrt(n) * (mean(rexp(n)) - 1))
  data.frame(n = factor(n, levels = sizes), standardized_mean = values)
}))
p <- ggplot(means, aes(standardized_mean)) +
  geom_histogram(aes(y = after_stat(density)), bins = 35, fill = "steelblue") +
  stat_function(fun = dnorm, color = "black") +
  facet_wrap(~n) + labs(title = "Central limit theorem: exponential population") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_clt.png"))
bootstrap <- replicate(4000, mean(sample(df$exponential, replace = TRUE)))
interval <- quantile(bootstrap, c(.025,.975))
p <- ggplot(data.frame(mean = bootstrap), aes(mean)) +
  geom_histogram(bins = 35) + geom_vline(xintercept = interval, color = "firebrick") +
  labs(title = "Bootstrap percentile interval") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_bootstrap.png"))
points <- matrix(runif(30000,-1,1), ncol = 2)
inside <- rowSums(points^2) <= 1
pi_hat <- 4 * mean(inside)
se <- 4 * sqrt(mean(inside)*(1-mean(inside))/length(inside))
write.csv(data.frame(estimate = c("bootstrap_mean","monte_carlo_pi"),
                     point = c(mean(df$exponential), pi_hat),
                     lower = c(interval[1],pi_hat-1.96*se),
                     upper = c(interval[2],pi_hat+1.96*se)),
          file.path(out,"sampling_estimates.csv"), row.names = FALSE)
