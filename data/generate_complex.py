"""Configurable multivariable synthetic data for regression and SQL exercises."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    n: int = 400
    features: int = 6
    seed: int = 44
    correlation: float = .6
    interaction: float = 1.5
    nonlinear: float = .8
    noise: float = .5
    missing_rate: float = .04
    outlier_rate: float = .025
    groups: int = 20

    def validate(self):
        if self.n < 30 or not 3 <= self.features <= 100 or not 2 <= self.groups <= self.n:
            raise ValueError("Require n >= 30, 3-100 features, and 2 <= groups <= n")
        if self.seed < 0 or not np.isfinite([self.correlation,self.interaction,self.nonlinear,self.noise,
                self.missing_rate,self.outlier_rate]).all():
            raise ValueError("Seed must be nonnegative and numeric settings finite")
        if not -.99 < self.correlation < .99 or self.noise < 0:
            raise ValueError("Correlation must be between -0.99 and 0.99; noise must be nonnegative")
        if not 0 <= self.missing_rate < .5 or not 0 <= self.outlier_rate < .5:
            raise ValueError("Missing and outlier fractions must be in [0, .5)")


def generate(config=Config()):
    config.validate()
    rng = np.random.default_rng(config.seed)
    p=config.features
    positions=np.arange(p)
    cov=config.correlation**np.abs(positions[:,None]-positions[None,:])
    X=rng.multivariate_normal(np.zeros(p),cov,size=config.n)
    group=np.arange(config.n)%config.groups
    rng.shuffle(group)
    group_effect=rng.normal(0,.5,config.groups)
    coefficients=np.linspace(1.6,.15,p)*np.where(positions%2==0,1,-1)
    target=(X@coefficients + config.interaction*X[:,0]*X[:,1]
            + config.nonlinear*np.sin(2*X[:,2]) + group_effect[group]
            + config.noise*rng.normal(size=config.n))
    contaminated=rng.choice(config.n,size=int(config.outlier_rate*config.n),replace=False)
    target[contaminated]+=rng.choice([-1,1],len(contaminated))*rng.uniform(5,10,len(contaminated))
    # Missingness added only to predictors after generating the response.
    missing=rng.choice(X.size,size=int(config.missing_rate*X.size),replace=False)
    X.flat[missing]=np.nan
    frame=pd.DataFrame(X,columns=[f"x{i+1}" for i in range(p)])
    frame["target"]=target;frame["group_id"]=group
    frame["is_outlier"]=np.isin(np.arange(config.n),contaminated).astype(int)
    return frame


def write_dataset(output_dir, config=Config()):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    frame=generate(config)
    frame.to_csv(out/"complex_regression.csv",index=False,float_format="%.8f",lineterminator="\n")
    (out/"generation_config.json").write_text(json.dumps(asdict(config),indent=2)+"\n")
    return frame


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    defaults=Config()
    for field,value in asdict(defaults).items():
        p.add_argument("--"+field.replace("_","-"),type=type(value),default=value)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/synthetic_complex"))
    a=p.parse_args()
    out=a.output_dir;del a.output_dir
    print(f"Wrote {len(write_dataset(out,Config(**vars(a))))} rows to {out}")
