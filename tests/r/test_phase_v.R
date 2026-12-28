# Run from repository root with Rscript tests/r/test_phase_v.R
source("time_series/r_templates.R")
d<-read_ts("trend_seasonal")
stopifnot(nrow(d)==240,identical(r_forecast(1:50,3,7,"naive"),rep(50L,3)),
          identical(r_forecast(1:50,9,7,"seasonal_naive"),rep(44:50,length.out=9)))
res<-r_backtest(d,7L,14L,3L,2L)
stopifnot(nrow(res$scores)==18,nrow(res$holdout)==14,
          all(res$scores$test_start-res$scores$origin==3),
          all(is.finite(res$holdout$prediction)))
changed<-d;changed$target[(nrow(d)-13):nrow(d)]<-changed$target[(nrow(d)-13):nrow(d)]+100
res2<-r_backtest(changed,7L,14L,3L,2L)
stopifnot(identical(res$model,res2$model),isTRUE(all.equal(res$holdout$prediction,res2$holdout$prediction)))
out<-tempfile("phaseV-R-");dir.create(out);r_run(out_dir=out)
stopifnot(all(file.exists(file.path(out,"trend_seasonal",c("fold_metrics.csv","leaderboard.csv","holdout_forecast.csv","forecast.png","decomposition_acf.png")))))
unlink(out,recursive=TRUE)
cat("Phase V R tests passed\n")
