"""Exploratory decomposition, stationarity tests and autocorrelation diagnostics."""
import argparse
from pathlib import Path
import warnings
import inspect
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller,kpss
from time_series.common import load_data,SCENARIOS
from time_series.visualization.plots import diagnostic_plots


def diagnostics(frame,period=7):
    y=frame.target.to_numpy()
    if period<2 or len(y)<3*period:raise ValueError("Insufficient data for three seasonal cycles")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a=adfuller(y,regression="c",autolag="AIC",**({"result_object":False} if "result_object" in inspect.signature(adfuller).parameters else {}))
    rows=[dict(test="ADF",statistic=a[0],p_value=a[1],lags=a[2],null="unit root",
               warnings=" | ".join(str(w.message) for w in caught))]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        k=kpss(y,regression="c",nlags="auto",**({"result_object":False} if "result_object" in inspect.signature(kpss).parameters else {}))
    rows.append(dict(test="KPSS",statistic=k[0],p_value=k[1],lags=k[2],null="level stationary",
                     warnings=" | ".join(str(w.message) for w in caught)))
    fit=STL(y,period=period,robust=True).fit()
    return pd.DataFrame(rows),pd.DataFrame({"timestamp":frame.timestamp,"observed":fit.observed,
                                            "trend":fit.trend,"seasonal":fit.seasonal,"residual":fit.resid})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scenario",choices=SCENARIOS,default="trend_seasonal")
    p.add_argument("--input",type=Path);p.add_argument("--period",type=int,default=7)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/diagnostics"))
    a=p.parse_args(argv);f=load_data(a.scenario,a.input);out=a.output_dir/a.scenario;out.mkdir(parents=True,exist_ok=True)
    tests,components=diagnostics(f,a.period)
    tests.to_csv(out/"stationarity.csv",index=False);components.to_csv(out/"decomposition.csv",index=False)
    diagnostic_plots(f,components,out)
    print(tests.to_string(index=False))


if __name__=="__main__":main()
