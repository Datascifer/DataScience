source("probability/r_helpers.R")
df <- read_phase_ii("distributions")
out <- phase_ii_dir("distributions")

# Named theoretical densities; discrete cases use mass, not density.
laws <- list(
  normal = list(fun = dnorm, discrete = FALSE),
  uniform = list(fun = dunif, discrete = FALSE),
  bernoulli = list(fun = function(x) dbinom(x, 1, .35), discrete = TRUE),
  binomial = list(fun = function(x) dbinom(x, 10, .35), discrete = TRUE),
  poisson = list(fun = function(x) dpois(x, 3), discrete = TRUE),
  exponential = list(fun = dexp, discrete = FALSE),
  gamma = list(fun = function(x) dgamma(x, shape = 2, scale = 1.5), discrete = FALSE),
  beta = list(fun = function(x) dbeta(x, 2, 5), discrete = FALSE),
  weibull = list(fun = function(x) dweibull(x, 1.6, 2), discrete = FALSE),
  lognormal = list(fun = function(x) dlnorm(x, .3, .55), discrete = FALSE),
  student_t = list(fun = function(x) dt(x, 5), discrete = FALSE)
)
png(file.path(out, "base_r_probability_laws.png"), width = 1500, height = 1250, res = 120)
par(mfrow = c(4,3), mar = c(3,3,3,1))
for(name in names(laws)) {
  values <- df[[name]]
  law <- laws[[name]]
  if(law$discrete) {
    x <- seq(min(values), max(values), by = 1)
    mass <- as.numeric(table(factor(values, levels = x))) / length(values)
    plot(x, mass, type = "h", lwd = 4, col = "steelblue",
         ylim = c(0, max(mass, law$fun(x)) * 1.1),
         main = name, xlab = "Value", ylab = "Mass")
    points(x, law$fun(x), pch = 19)
  } else {
    x <- seq(min(values), max(values), length.out = 200)
    h <- hist(values, breaks = 20, plot = FALSE)
    plot(h, freq = FALSE, col = "skyblue", main = name, xlab = "Value",
         ylim = c(0, max(h$density, law$fun(x)) * 1.1))
    lines(x, law$fun(x), lwd = 2)
  }
}
dev.off()
long <- stack(df)
names(long) <- c("value", "distribution")
p <- ggplot(long, aes(value)) + stat_ecdf(geom = "step") +
  facet_wrap(~distribution, scales = "free_x") +
  labs(title = "Empirical CDFs", y = "Cumulative probability") + theme_minimal()
save_plot(p, file.path(out, "ggplot2_empirical_cdf.png"))
