source("visualization/r_helpers.R")
df <- read_dataset("distributions")
out <- scenario_dir("distributions")
long <- stack(df)
names(long) <- c("value", "distribution")

p <- ggplot(long, aes(value, after_stat(density))) +
  geom_histogram(bins = 24, fill = "steelblue", color = "white") +
  geom_density(color = "firebrick", linewidth = 0.8) +
  facet_wrap(~distribution, scales = "free") +
  labs(title = "Synthetic distribution shapes", y = "Density") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_histograms_density.png"))
p <- ggplot(long, aes(distribution, value, fill = distribution)) +
  geom_boxplot(show.legend = FALSE) + theme_minimal()
save_plot(p, file.path(out, "ggplot2_boxplots.png"))
