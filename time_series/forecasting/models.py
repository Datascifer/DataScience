"""Point forecasting returns predictions and native intervals if available.

Only past targets and companion observations enter fits. Future x_known is
explicitly supplied only to SARIMAX; never pass validation targets.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.holtwinters import SimpleExpSmoothing,Holt,ExponentialSmoothing
from statsmodels.tsa.api import VAR

BASE_MODELS=("mean","naive","seasonal_naive","drift","ses","holt","holt_winters",
             "autoregression","arima","sarima","local_linear_trend","ridge_lags","random_forest_lags")
MODELS=(*BASE_MODELS,"sarimax","var","xgboost_lags")


@dataclass
class Forecast:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    converged: bool | None = None


def pack(pred, intervals=None, converged=None):
    y=np.asarray(pred,dtype=float).ravel()
    if not np.isfinite(y).all(): raise ValueError("Nonfinite prediction")
    lo=hi=np.full(len(y),np.nan)
    if intervals is not None:
        ci=np.asarray(intervals,dtype=float)
        if ci.shape!=(len(y),2) or not np.isfinite(ci).all() or (ci[:,0]>ci[:,1]).any():
            raise ValueError("Invalid prediction intervals")
        lo,hi=ci[:,0],ci[:,1]
    return Forecast(y,lo,hi,converged)


def recursive_lags(y,steps,period,kind,seed):
    lag=min(period+1,12); y=np.asarray(y)
    X=np.array([y[i-lag:i][::-1] for i in range(lag,len(y))])
    train=y[lag:]
    if kind=="ridge_lags": model=Ridge(alpha=1)
    elif kind=="random_forest_lags": model=RandomForestRegressor(n_estimators=60,min_samples_leaf=3,random_state=seed,n_jobs=1)
    else:
        from xgboost import XGBRegressor
        model=XGBRegressor(n_estimators=60,max_depth=3,learning_rate=.08,random_state=seed,n_jobs=1,verbosity=0)
    model.fit(X,train)
    history=list(y);out=[]
    for _ in range(steps):
        pred=float(model.predict(np.array(history[-lag:][::-1]).reshape(1,-1))[0])
        out.append(pred);history.append(pred)
    return pack(out)


def predict(name, train, steps, period=7, future_x=None, seed=44, alpha=.05):
    y=train.target.to_numpy(dtype=float)
    if not 2<=period or steps<1 or len(y)<max(30,3*period): raise ValueError("Too little history for period")
    if name=="mean": return pack(np.repeat(y.mean(),steps))
    if name=="naive": return pack(np.repeat(y[-1],steps))
    if name=="seasonal_naive": return pack(np.resize(y[-period:],steps))
    if name=="drift": return pack(y[-1]+np.arange(1,steps+1)*(y[-1]-y[0])/(len(y)-1))
    if name=="ses": return pack(SimpleExpSmoothing(y,initialization_method="estimated").fit().forecast(steps))
    if name=="holt": return pack(Holt(y,initialization_method="estimated").fit().forecast(steps))
    if name=="holt_winters": return pack(ExponentialSmoothing(y,trend="add",seasonal="add",seasonal_periods=period,
                                             initialization_method="estimated").fit().forecast(steps))
    if name in ("ridge_lags","random_forest_lags","xgboost_lags"): return recursive_lags(y,steps,period,name,seed)
    if name=="autoregression":
        fit=AutoReg(y,lags=min(period,6),trend="ct").fit()
        p=fit.get_prediction(start=len(y),end=len(y)+steps-1)
        return pack(p.predicted_mean,p.conf_int(alpha=alpha))
    if name=="var":
        if "companion" not in train: raise ValueError("VAR requires historical companion")
        pair=train[["target","companion"]].to_numpy(dtype=float)
        fit=VAR(pair).fit(maxlags=2,trend="c")
        mean,lo,hi=fit.forecast_interval(pair[-fit.k_ar:],steps=steps,alpha=alpha)
        return pack(mean[:,0],np.column_stack([lo[:,0],hi[:,0]]))
    if name=="arima": fit=ARIMA(y,order=(1,1,1)).fit()
    elif name=="sarima":
        fit=SARIMAX(y,order=(1,0,1),seasonal_order=(1,1,0,period),trend="c").fit(disp=False,maxiter=100)
    elif name=="sarimax":
        if "x_known" not in train or future_x is None or len(future_x)!=steps:
            raise ValueError("SARIMAX requires an explicitly known future x_known for every requested step")
        fit=SARIMAX(y,exog=train[["x_known"]].to_numpy(),order=(1,0,0),
                    seasonal_order=(1,0,0,period),trend="c").fit(disp=False,maxiter=100)
    elif name=="local_linear_trend":
        fit=UnobservedComponents(y,level="local linear trend").fit(disp=False,maxiter=100)
    else: raise ValueError(f"Unsupported model: {name}")
    kwargs={"exog":np.asarray(future_x).reshape(-1,1)} if name=="sarimax" else {}
    p=fit.get_forecast(steps=steps,**kwargs)
    converged=getattr(fit,"mle_retvals",{}).get("converged")
    return pack(p.predicted_mean,p.conf_int(alpha=alpha),None if converged is None else bool(converged))
