source("probability/r_helpers.R")
df <- read_phase_ii("diagnostics")
out <- phase_ii_dir("diagnostics")
png(file.path(out,"base_r_qq_pp.png"),width = 1500,height = 1000,res = 120)
par(mfrow = c(2,3))
for(name in names(df)) {
  values <- sort(df[[name]])
  p <- (seq_along(values)-.5)/length(values)
  mu <- mean(values)
  # Maximum-likelihood standard deviation (denominator n).
  sigma <- sqrt(mean((values-mu)^2))
  expected <- qnorm(p,mean = mu,sd = sigma)
  plot(expected,values,main = paste(name,"Q-Q"),xlab = "Fitted normal quantile",
       ylab = "Observed quantile")
  abline(a = 0,b = 1,lty = 2)
}
for(name in names(df)) {
  values <- sort(df[[name]])
  p <- (seq_along(values)-.5)/length(values)
  mu <- mean(values)
  sigma <- sqrt(mean((values-mu)^2))
  plot(pnorm(values,mu,sigma),p,main = paste(name,"P-P"),
       xlab = "Fitted normal CDF",ylab = "Empirical probability")
  abline(a = 0,b = 1,lty = 2)
}
dev.off()
