source("visualization/r_helpers.R")
df <- read_dataset("four_variables")
out <- scenario_dir("four_variables")
p <- ggplot(df, aes(x, y, color = z, size = w)) +
  geom_point(alpha = 0.65) + scale_color_viridis_c() +
  scale_size_continuous(range = c(1, 6)) +
  labs(title = "Four-variable scatter", color = "z", size = "w") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_four_variables.png"))

correlations <- as.data.frame(as.table(cor(df[c("x", "z", "w", "y")])))
names(correlations) <- c("variable_1", "variable_2", "r")
p <- ggplot(correlations, aes(variable_1, variable_2, fill = r)) +
  geom_tile() + geom_text(aes(label = sprintf("%.2f", r))) +
  scale_fill_gradient2(low = "steelblue", high = "firebrick", limits = c(-1, 1)) +
  coord_equal() + labs(title = "Pearson correlation", x = NULL, y = NULL) + theme_minimal()
save_plot(p, file.path(out, "ggplot2_correlation.png"))
png(file.path(out, "base_r_scatter_matrix.png"), width = 1200, height = 1200, res = 120)
pairs(df[c("x", "z", "w", "y")], pch = 19, col = adjustcolor("steelblue", alpha.f = 0.5))
dev.off()
