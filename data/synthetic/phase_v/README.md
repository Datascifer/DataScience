# Phase V synthetic daily time series

Eight CSVs, seed 44 and 240 days per file by default (1,920 observations).
All data are simulated. Dates start on 2022-01-01; they are simply a calendar
index, not historical observations. The configuration JSON records generator
parameters. Recreate data or customize the experiment:

```bash
python -m data.generate_phase_v
python -m data.generate_phase_v --seed 123 --n 500 --period 12 --trend .08 --season-amplitude 4 --autocorrelation .8 --noise 1 --anomaly-rate .03 --regime-shift 7 --output-dir outputs/custom_time_series
```

Use matching `--period` in the model/diagnostic commands when changing the
generator's season length (also pass `--input` for an alternate output path).

| File | Columns beyond timestamp and target | Simulation |
|---|---|---|
| trend_seasonal.csv | none | Additive trend + periodic sine + normal noise |
| autoregressive.csv | none | AR(1) with coefficient configurable by autocorrelation |
| exogenous.csv | x_known | Planned calendar regressor + seasonal signal + AR component |
| multivariate.csv | companion | Stable bivariate VAR(1)-style simulation |
| volatility.csv | true_variance | Zero-mean GARCH-like innovations with evolving conditional variance |
| regime.csv | change_point | Abrupt level shifts at one-third/two-thirds of history |
| anomalies.csv | anomaly_event | Seasonal + AR series with injected positive/negative spikes |
| white_noise.csv | none | Independent Gaussian noise control |

`timestamp` is increasing, unique and daily. `target` is the observed
synthetic value. `companion` and `x_known` are model-specific inputs;
`true_variance`, `change_point` and `anomaly_event` are **evaluation metadata**
never used to fit forecasting, detection or volatility models. CSV floats are
rounded to eight decimals. `anomaly_rate` controls the number of injected
spikes (floor of rate × n); spikes are placed after the initial period,
not guaranteed in every split. `period` sets the synthetic seasonal length
in days; the VAR and GARCH simulation parameters are fixed as described in
the code. A period is unrelated to a financial trading calendar.

Use real data only after explicitly mapping schema, timezone/calendar, missing
values and known-future covariates. The workflow rejects missing or irregular
series instead of silently interpolating across future information.
