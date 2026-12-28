# Classical ML with a numeric synthetic fixture.
# Rscript machine_learning/supervised/r_templates.R classification
# Rscript machine_learning/supervised/r_templates.R regression
# Install ggplot2, rpart and optional ranger, glmnet, xgboost, lightgbm, catboost.
source("visualization/r_helpers.R")
args <- commandArgs(trailingOnly = TRUE)
task <- if(length(args)) args[1] else "classification"
stopifnot(task %in% c("classification","regression"))
binary <- task == "classification"
scenario <- if(binary) "nonlinear" else "regression"
df <- read.csv(file.path("data","synthetic","phase_iii",paste0(scenario,".csv")))
df <- df[setdiff(names(df),c("group_id","is_outlier"))]
out <- scenario_dir(file.path("phase_iii","classical_ml",task))
set.seed(44)
# Stratify binary split; regression uses simple randomized split.
train_idx <- if(binary) unlist(lapply(split(seq_len(nrow(df)),df$target),function(i)
  sample(i,floor(.75*length(i))))) else sample(seq_len(nrow(df)),floor(.75*nrow(df)))
train <- df[train_idx,]; test <- df[-train_idx,]
xcols <- setdiff(names(df),"target")
f <- reformulate(xcols,response="target")
to_xy <- function(d) as.matrix(d[,xcols,drop=FALSE])
score <- function(y,p) {
  if(!binary) return(sqrt(mean((y-p)^2)))
  pred <- as.integer(p>=.5)
  f1 <- sapply(0:1,function(k) {
    tp <- sum(y==k & pred==k); fp <- sum(y!=k & pred==k); fn <- sum(y==k & pred!=k)
    if(2*tp+fp+fn==0) 0 else 2*tp/(2*tp+fp+fn)
  })
  mean(f1)
}

# Every function fits only its fold's training data and predicts validation rows.
predictors <- list(
  linear = function(tr,va) {
    if(binary) predict(glm(f,data=tr,family=binomial()),newdata=va,type="response")
    else predict(lm(f,data=tr),newdata=va)
  },
  tree = function(tr,va) {
    if(binary) {
      tr$target <- factor(tr$target,levels=0:1)
      m <- rpart::rpart(f,data=tr,method="class")
      predict(m,newdata=va,type="prob")[,"1"]
    } else predict(rpart::rpart(f,data=tr,method="anova"),newdata=va)
  }
)
optional <- c("ranger","glmnet","xgboost","lightgbm","catboost")
available <- setNames(vapply(optional,requireNamespace,logical(1),quietly=TRUE),optional)
write.csv(data.frame(package=optional,available=available),
          file.path(out,"optional_packages.csv"),row.names=FALSE)
if(available["ranger"]) predictors$random_forest <- function(tr,va) {
  if(binary) tr$target <- factor(tr$target,levels=0:1)
  m <- ranger::ranger(f,data=tr,num.trees=60,num.threads=1,seed=44,probability=binary)
  p <- predict(m,data=va)$predictions
  if(binary) p[,"1"] else p
}
if(available["glmnet"]) predictors$elastic_net <- function(tr,va) {
  m <- glmnet::glmnet(to_xy(tr),tr$target,family=if(binary) "binomial" else "gaussian",
                      alpha=.5,lambda=.05)
  as.numeric(predict(m,newx=to_xy(va),s=.05,type="response"))
}
if(available["xgboost"]) predictors$xgboost <- function(tr,va) {
  d <- xgboost::xgb.DMatrix(to_xy(tr),label=tr$target)
  m <- xgboost::xgb.train(params=list(objective=if(binary) "binary:logistic" else "reg:squarederror",
    max_depth=4,eta=.1,nthread=1,seed=44,tree_method="hist"),data=d,nrounds=60,verbose=0)
  as.numeric(predict(m,to_xy(va)))
}
if(available["lightgbm"]) predictors$lightgbm <- function(tr,va) {
  d <- lightgbm::lgb.Dataset(to_xy(tr),label=tr$target)
  m <- lightgbm::lgb.train(params=list(objective=if(binary) "binary" else "regression",
    num_leaves=15,learning_rate=.1,num_threads=1,seed=44,verbosity=-1),data=d,nrounds=60)
  as.numeric(predict(m,to_xy(va)))
}
if(available["catboost"]) predictors$catboost <- function(tr,va) {
  d <- catboost::catboost.load_pool(to_xy(tr),label=tr$target)
  e <- catboost::catboost.load_pool(to_xy(va))
  m <- catboost::catboost.train(d,params=list(loss_function=if(binary) "Logloss" else "RMSE",
      iterations=60,depth=4,thread_count=1,random_seed=44,verbose=FALSE,allow_writing_files=FALSE))
  as.numeric(catboost::catboost.predict(m,e,prediction_type=if(binary) "Probability" else "RawFormulaVal"))
}
folds <- integer(nrow(train))
if(binary) {
  for(i in split(seq_len(nrow(train)),train$target)) folds[i] <- sample(rep(1:3,length.out=length(i)))
} else folds <- sample(rep(1:3,length.out=nrow(train)))
results <- do.call(rbind,lapply(names(predictors),function(name) {
  scores <- sapply(1:3,function(k) score(train[folds==k,]$target,
    predictors[[name]](train[folds!=k,],train[folds==k,])))
  data.frame(model=name,mean_cv=mean(scores),sd_cv=sd(scores))
}))
results <- results[order(results$mean_cv,decreasing=binary),]
write.csv(results,file.path(out,"training_cv.csv"),row.names=FALSE)
best <- results$model[1]
pred <- predictors[[best]](train,test)
write.csv(data.frame(model=best,metric=if(binary) "macro_f1" else "rmse",
                     holdout=score(test$target,pred)),file.path(out,"holdout_score.csv"),row.names=FALSE)
p <- ggplot(results,aes(reorder(model,mean_cv),mean_cv)) + geom_col(fill="steelblue") +
  geom_errorbar(aes(ymin=mean_cv-sd_cv,ymax=mean_cv+sd_cv),width=.15) + coord_flip() +
  labs(title="Training-fold model comparison",x="Model",y=if(binary) "Macro F1" else "RMSE") + theme_minimal()
save_plot(p,file.path(out,"cv_comparison.png"))
