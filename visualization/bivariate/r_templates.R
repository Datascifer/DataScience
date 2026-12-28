source("visualization/r_helpers.R")
df <- read_dataset("bivariate")
out <- scenario_dir("bivariate")
long <- data.frame(x = rep(df$x, 4), stack(df[-1]))
names(long) <- c("x", "y", "relationship")
p <- ggplot(long, aes(x, y)) +
  geom_point(alpha = 0.5) +
  geom_smooth(data = subset(long, relationship != "nonlinear"),
              method = "lm", formula = y ~ x, se = FALSE) +
  geom_smooth(data = subset(long, relationship == "nonlinear"),
              method = "lm", formula = y ~ poly(x, 2), se = FALSE) +
  facet_wrap(~relationship, scales = "free_y") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_bivariate_scatter.png"))

p <- ggplot(df, aes(x, linear_positive)) +
  geom_bin_2d(bins = 24) + scale_fill_viridis_c() +
  labs(title = "Joint binned density", y = "y") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_joint_density.png"))
