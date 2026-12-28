"""Linear, regularized, robust, nonparametric and generalized linear regressors."""
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.utils.validation import check_X_y,check_array,check_is_fitted
from sklearn.metrics.pairwise import euclidean_distances
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (LinearRegression,Ridge,Lasso,ElasticNet,BayesianRidge,
    HuberRegressor,RANSACRegressor,TheilSenRegressor,PoissonRegressor,GammaRegressor,TweedieRegressor)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,WhiteKernel
from machine_learning.supervised.ensemble import ensemble_models


class KernelMeanRegressor(RegressorMixin,BaseEstimator):
    """Gaussian Nadaraya-Watson local-constant smoother with stable weights."""
    def __init__(self,bandwidth=1.0):
        self.bandwidth=bandwidth

    def fit(self,X,y):
        if self.bandwidth<=0: raise ValueError("bandwidth must be positive")
        self.X_,self.y_=check_X_y(X,y)
        self.n_features_in_=self.X_.shape[1]
        return self

    def predict(self,X):
        check_is_fitted(self)
        X=check_array(X)
        if X.shape[1]!=self.n_features_in_: raise ValueError("feature count mismatch")
        logw=-euclidean_distances(X,self.X_,squared=True)/(2*self.bandwidth**2)
        logw-=logw.max(axis=1,keepdims=True)
        w=np.exp(logw)
        return (w@self.y_)/w.sum(axis=1)


def regressor_models(scenario="regression",boosters=True,seed=44):
    models={"dummy":DummyRegressor(),
            "ols":LinearRegression(),"ridge":Ridge(alpha=1.0),
            "lasso":Lasso(alpha=.05,max_iter=10000),
            "elastic_net":ElasticNet(alpha=.05,l1_ratio=.5,max_iter=10000),
            "bayesian_ridge":BayesianRidge(),
            "huber":HuberRegressor(max_iter=1000),
            "ransac":RANSACRegressor(estimator=LinearRegression(),random_state=seed,max_trials=100),
            "theil_sen":TheilSenRegressor(random_state=seed,max_subpopulation=500,n_jobs=1),
            "knn":KNeighborsRegressor(n_neighbors=7),
            "svr":SVR(C=5),"decision_tree":DecisionTreeRegressor(max_depth=5,random_state=seed),
            "kernel_ridge":KernelRidge(alpha=.7,kernel="rbf",gamma=.25),
            "kernel_mean":KernelMeanRegressor(bandwidth=.9),
            "gaussian_process":GaussianProcessRegressor(kernel=RBF(1.0)+WhiteKernel(.5),
                optimizer=None,normalize_y=True,random_state=seed)}
    if scenario=="count_target": models["poisson_glm"]=PoissonRegressor(alpha=.05,max_iter=1000)
    if scenario=="positive_target": models["gamma_glm"]=GammaRegressor(alpha=.05,max_iter=1000)
    if scenario=="tweedie_target": models["tweedie_glm"]=TweedieRegressor(power=1.5,alpha=.05,link="log",max_iter=1000)
    models.update(ensemble_models("regression",boosters,seed))
    return models
