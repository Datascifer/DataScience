source("probability/r_helpers.R")
df <- read_phase_ii("joint_gaussian")
out <- phase_ii_dir("multivariate")
# Known Gaussian parameters: means (1,2), variances (4,4), covariance 2.4.
grid <- data.frame(x = seq(-6,8,length.out = 100))
grid$conditional_mean <- 2 + (2.4/4)*(grid$x-1)
conditional_sd <- sqrt(4-2.4^2/4)
grid$lower <- grid$conditional_mean-1.96*conditional_sd
grid$upper <- grid$conditional_mean+1.96*conditional_sd
p <- ggplot(df, aes(x,y)) +
  geom_ribbon(data = grid, aes(x = x, ymin = lower, ymax = upper),
              inherit.aes = FALSE, fill = "steelblue", alpha = .2) +
  geom_point(alpha = .5) +
  geom_line(data = grid, aes(x = x,y = conditional_mean), linewidth = 1) +
  labs(title = "Known Gaussian conditional mean and 95% outcome interval") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_conditional.png"))
p <- ggplot(df, aes(x,y)) + geom_point(alpha = .5) + geom_density_2d() +
  labs(title = "Joint empirical density contours") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_joint_density.png"))
