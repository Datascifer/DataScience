"""CPU-only ensemble model factories; fixed seeds and bounded work."""
from sklearn.ensemble import (RandomForestClassifier,RandomForestRegressor,
    ExtraTreesClassifier,ExtraTreesRegressor,BaggingClassifier,BaggingRegressor,
    AdaBoostClassifier,AdaBoostRegressor,GradientBoostingClassifier,GradientBoostingRegressor,
    HistGradientBoostingClassifier,HistGradientBoostingRegressor,VotingClassifier,VotingRegressor,
    StackingClassifier,StackingRegressor)
from sklearn.linear_model import LogisticRegression,Ridge


def ensemble_models(task, boosters=True, seed=44):
    """Boosters are installed via requirements-ml.txt; never substitute silently."""
    if task=="classification":
        rf=RandomForestClassifier(n_estimators=60,random_state=seed,n_jobs=1)
        extra=ExtraTreesClassifier(n_estimators=60,random_state=seed,n_jobs=1)
        models={"random_forest":rf,"extra_trees":extra,
            "bagging":BaggingClassifier(n_estimators=25,random_state=seed,n_jobs=1),
            "adaboost":AdaBoostClassifier(n_estimators=40,random_state=seed),
            "gradient_boosting":GradientBoostingClassifier(n_estimators=60,random_state=seed),
            "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=60,random_state=seed),
            "voting":VotingClassifier([("lr",LogisticRegression(max_iter=2000)),("rf",rf)],voting="soft",n_jobs=1),
            "stacking":StackingClassifier([("lr",LogisticRegression(max_iter=2000)),("rf",rf)],
                final_estimator=LogisticRegression(max_iter=2000),cv=3,n_jobs=1)}
    elif task=="regression":
        rf=RandomForestRegressor(n_estimators=60,random_state=seed,n_jobs=1)
        extra=ExtraTreesRegressor(n_estimators=60,random_state=seed,n_jobs=1)
        models={"random_forest":rf,"extra_trees":extra,
            "bagging":BaggingRegressor(n_estimators=25,random_state=seed,n_jobs=1),
            "adaboost":AdaBoostRegressor(n_estimators=40,random_state=seed),
            "gradient_boosting":GradientBoostingRegressor(n_estimators=60,random_state=seed),
            "hist_gradient_boosting":HistGradientBoostingRegressor(max_iter=60,random_state=seed),
            "voting":VotingRegressor([("ridge",Ridge()),("rf",rf)],n_jobs=1),
            "stacking":StackingRegressor([("ridge",Ridge()),("rf",rf)],final_estimator=Ridge(),cv=3,n_jobs=1)}
    else: raise ValueError("Unknown task")
    if boosters:
        from xgboost import XGBClassifier,XGBRegressor
        from lightgbm import LGBMClassifier,LGBMRegressor
        from catboost import CatBoostClassifier,CatBoostRegressor
        xgb,lgb,cat=(XGBClassifier,LGBMClassifier,CatBoostClassifier) if task=="classification" else (XGBRegressor,LGBMRegressor,CatBoostRegressor)
        models.update({
            "xgboost":xgb(n_estimators=60,max_depth=4,learning_rate=.1,tree_method="hist",device="cpu",n_jobs=1,random_state=seed,verbosity=0),
            "lightgbm":lgb(n_estimators=60,num_leaves=15,learning_rate=.1,random_state=seed,n_jobs=1,verbosity=-1),
            "catboost":cat(iterations=60,depth=4,learning_rate=.1,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False,task_type="CPU"),
        })
    return models


def native_catboost(X_train,y_train,X_test,task="classification",seed=44):
    """CatBoost native category path: preserve numeric NaNs and label missing strings."""
    from catboost import CatBoostClassifier,CatBoostRegressor
    train,test=X_train.copy(),X_test.copy()
    cats=list(train.select_dtypes(exclude="number").columns)
    for col in cats:
        train[col]=train[col].fillna("__missing__").astype(str)
        test[col]=test[col].fillna("__missing__").astype(str)
    cls=CatBoostClassifier if task=="classification" else CatBoostRegressor
    model=cls(iterations=60,depth=4,random_seed=seed,thread_count=1,verbose=False,
              allow_writing_files=False,task_type="CPU",cat_features=cats)
    model.fit(train,y_train)
    return model,model.predict(test).ravel()
