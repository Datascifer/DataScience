# Base R forecasting and diagnostic examples; no external packages required.
# Rscript time_series/r_templates.R trend_seasonal 7 14
read_ts <- function(scenario, file=NULL) {
  path <- if(is.null(file)) file.path("data","synthetic","phase_v",paste0(scenario,".csv")) else file
  d <- read.csv(path)
  stopifnot(all(c("timestamp","target") %in% names(d)), nrow(d)>=30, all(is.finite(d$target)))
  d$timestamp <- as.Date(d$timestamp)
  stopifnot(!anyNA(d$timestamp),!anyDuplicated(d$timestamp),all(diff(d$timestamp)==1))
  d
}
# Same explicit temporal boundary as Python; do not expose future targets to fit.
r_forecast <- function(y, h, period, model) {
  stopifnot(length(y)>=3*period,h>=1,period>=2)
  if(model=="naive") return(rep(tail(y,1),h))
  if(model=="seasonal_naive") return(rep(tail(y,period),length.out=h))
  if(model=="drift") return(tail(y,1)+seq_len(h)*(tail(y,1)-y[1])/(length(y)-1))
  if(model=="arima") return(as.numeric(predict(arima(y,order=c(1,1,1)),n.ahead=h)$pred))
  if(model=="sarima") return(as.numeric(predict(arima(y,order=c(1,0,1),
      seasonal=list(order=c(1,1,0),period=period)),n.ahead=h)$pred))
  if(model=="holt_winters") return(as.numeric(predict(HoltWinters(ts(y,frequency=period)),n.ahead=h)))
  stop("Unknown model")
}
r_backtest <- function(d,period=7L,h=14L,folds=3L,gap=0L) {
  stopifnot(h>=1,folds>=1,gap>=0,period>=2)
  n <- nrow(d);dev_end <- n-h-gap
  first <- dev_end-folds*h+1L
  stopifnot(first-gap-1L>=max(36,3*period))
  names <- c("naive","seasonal_naive","drift","arima","sarima","holt_winters")
  rows <- list();i <- 0
  for(model in names) for(fold in seq_len(folds)) {
    test_start <- first+(fold-1)*h
    origin <- test_start-gap-1L
    pred <- tail(r_forecast(d$target[seq_len(origin)],gap+h,period,model),h)
    actual <- d$target[test_start:(test_start+h-1L)]
    i<-i+1;rows[[i]]<-data.frame(model,fold,origin,test_start,mae=mean(abs(actual-pred)),
                                    rmse=sqrt(mean((actual-pred)^2)))
  }
  scores <- do.call(rbind,rows);aggregate_scores <- aggregate(cbind(mae,rmse)~model,scores,mean)
  aggregate_scores <- aggregate_scores[order(aggregate_scores$mae,aggregate_scores$model),]
  winner <- aggregate_scores$model[1]
  pred <- tail(r_forecast(d$target[seq_len(dev_end)],gap+h,period,winner),h)
  idx <- (n-h+1L):n
  list(scores=scores,leaderboard=aggregate_scores,model=winner,
       holdout=data.frame(timestamp=d$timestamp[idx],actual=d$target[idx],prediction=pred))
}
r_run <- function(scenario="trend_seasonal",period=7L,h=14L,out_dir="outputs/r/phase_v") {
  d <- read_ts(scenario);res<-r_backtest(d,period,h)
  out<-file.path(out_dir,scenario);dir.create(out,recursive=TRUE,showWarnings=FALSE)
  write.csv(res$scores,file.path(out,"fold_metrics.csv"),row.names=FALSE)
  write.csv(res$leaderboard,file.path(out,"leaderboard.csv"),row.names=FALSE)
  write.csv(res$holdout,file.path(out,"holdout_forecast.csv"),row.names=FALSE)
  png(file.path(out,"forecast.png"),width=1100,height=650)
  plot(d$timestamp,d$target,type="l",col="grey50",xlab="Date",ylab="Target",main=paste("Selected temporal CV model:",res$model))
  lines(res$holdout$timestamp,res$holdout$prediction,col="steelblue",lwd=2)
  abline(v=as.numeric(min(res$holdout$timestamp)),lty=2)
  legend("topleft",c("Observed","Holdout forecast"),col=c("grey50","steelblue"),lty=1,bty="n")
  dev.off()
  png(file.path(out,"decomposition_acf.png"),width=1100,height=750)
  par(mfrow=c(2,2));fit<-stl(ts(d$target,frequency=period),s.window="periodic")
  plot(fit$time.series[,"trend"],type="l",main="Retrospective STL trend")
  plot(fit$time.series[,"seasonal"],type="l",main="Retrospective seasonality")
  acf(d$target,main="ACF");pacf(d$target,main="PACF");dev.off()
  invisible(res)
}
if(sys.nframe()==0L) {
  args<-commandArgs(trailingOnly=TRUE)
  r_run(if(length(args)>=1) args[1] else "trend_seasonal",
        if(length(args)>=2) as.integer(args[2]) else 7L,
        if(length(args)>=3) as.integer(args[3]) else 14L)
}
