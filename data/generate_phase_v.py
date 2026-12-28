"""Seeded daily time-series scenarios; ground-truth metadata is never a feature."""
import argparse
from pathlib import Path
from dataclasses import asdict, dataclass
import json
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "synthetic" / "phase_v"
SCENARIOS = ("trend_seasonal", "autoregressive", "exogenous", "multivariate",
             "volatility", "regime", "anomalies", "white_noise")


@dataclass(frozen=True)
class Config:
    n: int = 240
    seed: int = 44
    period: int = 7
    trend: float = .035
    season_amplitude: float = 3.
    autocorrelation: float = .7
    noise: float = .65
    anomaly_rate: float = .04
    regime_shift: float = 5.

    def validate(self):
        if self.n < 120 or not 2 <= self.period <= self.n//8 or self.seed < 0:
            raise ValueError("Require n >= 120, period 2..n//8, nonnegative seed")
        values=[self.trend,self.season_amplitude,self.autocorrelation,self.noise,self.anomaly_rate,self.regime_shift]
        if not np.isfinite(values).all() or abs(self.autocorrelation)>=.98 or self.noise<=0:
            raise ValueError("Finite settings, positive noise, |autocorrelation| < .98")
        if not 0 <= self.anomaly_rate <= .15:
            raise ValueError("anomaly_rate must be between 0 and .15")


def generate(config=Config()):
    config.validate()
    rng=np.random.default_rng(config.seed); n=config.n; t=np.arange(n)
    dates=pd.date_range("2022-01-01",periods=n,freq="D").strftime("%Y-%m-%d")
    def table(y,**kwargs):
        return pd.DataFrame({"timestamp":dates,"target":y,**kwargs})
    season=config.season_amplitude*np.sin(2*np.pi*t/config.period)
    trend=20+config.trend*t
    y=trend+season+rng.normal(0,config.noise,n)
    series={"trend_seasonal":table(y)}
    ar=np.zeros(n); eps=rng.normal(0,config.noise,n)
    for i in range(1,n): ar[i]=config.autocorrelation*ar[i-1]+eps[i]
    series["autoregressive"]=table(ar)
    # Simulated planned calendar signal known ahead of every origin; no future observed outcomes.
    known=((t%config.period)==0).astype(float)+.4*np.cos(2*np.pi*t/(config.period*4))
    series["exogenous"]=table(15+.5*season+4*known+ar,x_known=known)
    pair=np.zeros((n,2)); a=np.array([[.58,.22],[-.18,.46]])
    for i in range(1,n): pair[i]=a@pair[i-1]+rng.normal(0,config.noise,2)
    series["multivariate"]=table(pair[:,0],companion=pair[:,1])
    # Mean-zero synthetic innovations and known conditional variance (metadata).
    var=np.ones(n); returns=np.zeros(n); returns[0]=rng.normal()
    for i in range(1,n):
        var[i]=.08+.12*returns[i-1]**2+.80*var[i-1]
        returns[i]=np.sqrt(var[i])*rng.normal()
    series["volatility"]=table(returns,true_variance=var)
    boundaries=np.zeros(n,dtype=int); boundaries[n//3]=1; boundaries[2*n//3]=1
    level=np.where(t<n//3,0,np.where(t<2*n//3,config.regime_shift,-config.regime_shift/2))
    series["regime"]=table(10+level+rng.normal(0,config.noise,n),change_point=boundaries)
    # Place events throughout the series, including training; evaluators do not remove labels.
    base=15+season+ar
    idx=rng.choice(np.arange(config.period,n),int(config.anomaly_rate*n),replace=False)
    contaminated=base.copy(); contaminated[idx]+=rng.choice([-1,1],len(idx))*max(4,8*config.noise)
    series["anomalies"]=table(contaminated,anomaly_event=np.isin(t,idx).astype(int))
    series["white_noise"]=table(rng.normal(0,config.noise,n))
    return series


def write_datasets(out=DATA_DIR, config=Config()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frames=generate(config)
    for name,frame in frames.items():
        frame.to_csv(out/f"{name}.csv",index=False,float_format="%.8f",lineterminator="\n")
    (out/"generation_config.json").write_text(json.dumps(asdict(config),indent=2)+"\n")
    return frames


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key,value in asdict(Config()).items():
        p.add_argument("--"+key.replace("_","-"),type=type(value),default=value)
    p.add_argument("--output-dir",type=Path,default=DATA_DIR)
    a=p.parse_args();out=a.output_dir;del a.output_dir
    print(f"Wrote {len(write_datasets(out,Config(**vars(a))))} time-series datasets to {out}")
