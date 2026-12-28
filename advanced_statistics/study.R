library(survival)
library(mgcv)
library(nlme)
d <- read.csv("outputs/vi/subjects.csv")
d$group_id <- factor(d$group_id)
p <- fitted(glm(treated ~ x, family=binomial(), data=d))
a <- d$treated
ipw <- mean(d$outcome*(a/p - (1-a)/(1-p)))
iv <- cov(d$instrument,d$iv_y)/cov(d$instrument,d$dose)
did <- coef(lm(I(followup-baseline) ~ treated,d))[2]
mixed <- fixef(lme(repeated ~ x,random=~1|group_id,data=d))[2]
smooth <- coef(gam(outcome ~ treated+s(x),data=d))[2]
cox <- coef(coxph(Surv(duration,observed) ~ x,data=d))[1]
ab <- t.test(response ~ arm,data=d)
png("outputs/vi/survival.png")
plot(survfit(Surv(duration, observed) ~ 1,data=d),xlab="Time",ylab="Survival")
invisible(dev.off())
# Default fixture checks
print(c(ipw,iv,did,mixed,smooth,cox))
stopifnot(max(abs(c(ipw,iv,did,mixed,smooth,-diff(ab$estimate))-2))<.25,abs(cox-.5)<.15)
