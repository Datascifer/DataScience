"""Run a complete small teaching suite; no external data or paid compute."""
import argparse
from pathlib import Path
from time_series.forecasting.backtest import main as points
from time_series.forecasting.models import BASE_MODELS
from time_series.anomalies.detect import main as anomalies
from time_series.anomalies.change_points import main as breaks
from time_series.volatility.backtest import main as volatility
from time_series.diagnostics.run import main as diagnostics
from sql.dialects.run import main as sql


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/phase_v/suite"))
    p.add_argument("--include-xgboost",action="store_true")
    a=p.parse_args(argv);out=a.output_dir
    all_models=list(BASE_MODELS)+(["xgboost_lags"] if a.include_xgboost else [])
    points(["--scenario","trend_seasonal","--models",*all_models,"--output-dir",str(out/"forecasting")])
    cases={"autoregressive":["naive","autoregression","arima","ridge_lags"],
           "exogenous":["seasonal_naive","arima","sarimax"],
           "multivariate":["naive","autoregression","var"],
           "regime":["naive","drift","local_linear_trend"],
           "anomalies":["seasonal_naive","holt_winters","ridge_lags"],
           "white_noise":["mean","naive","arima"]}
    for scenario,models in cases.items():
        points(["--scenario",scenario,"--models",*models,"--output-dir",str(out/"forecasting")])
    anomalies(["--output-dir",str(out/"anomalies")])
    breaks(["--output-dir",str(out/"change_points")])
    volatility(["--output-dir",str(out/"volatility")])
    diagnostics(["--output-dir",str(out/"diagnostics")])
    sql(["--output-dir",str(out/"sql")])


if __name__=="__main__":main()
