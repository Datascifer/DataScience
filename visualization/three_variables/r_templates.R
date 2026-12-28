source("visualization/r_helpers.R")
df <- read_dataset("three_variables")
out <- scenario_dir("three_variables")
p <- ggplot(df, aes(x, y, color = z)) +
  geom_point(alpha = 0.8) + scale_color_viridis_c() +
  labs(title = "Two predictors and one response", color = "z predictor") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_three_variables.png"))

# Descriptive response surface: x, z axes, fitted response as height.
model <- lm(y ~ x * z, data = df)
x <- seq(min(df$x), max(df$x), length.out = 35)
z <- seq(min(df$z), max(df$z), length.out = 35)
grid <- expand.grid(x = x, z = z)
surface <- matrix(predict(model, newdata = grid), nrow = length(x))
png(file.path(out, "base_r_response_surface.png"), width = 1200, height = 900, res = 120)
persp(x, z, surface, theta = 35, phi = 25, col = "skyblue",
      xlab = "x", ylab = "z", zlab = "Fitted y", main = "Interaction response surface")
dev.off()
