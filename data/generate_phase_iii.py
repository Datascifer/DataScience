"""Reproducible artificial tabular benchmarks for classical machine learning."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_moons

DATA_DIR = Path(__file__).resolve().parent / "synthetic" / "phase_iii"
SEED = 44


def generate(n=240, seed=SEED):
    if n < 120 or n % 4:
        raise ValueError("n must be >= 120 and a multiple of four")
    rng = np.random.default_rng(seed)
    def classify(classes=2, features=2, informative=2, redundant=0, sep=1.6):
        x, y = make_classification(n_samples=n, n_features=features,
            n_informative=informative, n_redundant=redundant, n_clusters_per_class=1,
            n_classes=classes, class_sep=sep, flip_y=.03, random_state=seed+classes+features)
        frame = pd.DataFrame(x, columns=[f"x{i+1}" for i in range(features)])
        frame["target"] = y
        return frame

    linear = classify()
    linear["group_id"] = np.arange(n)//4  # split-key only; never a predictor
    x, y = make_moons(n_samples=n, noise=.16, random_state=seed)
    nonlinear = pd.DataFrame({"x1":x[:,0], "x2":x[:,1], "target":y})
    multiclass = classify(classes=3, features=4, informative=3, redundant=1)
    labels = np.zeros(n, dtype=int)
    labels[:max(12, n//10)] = 1
    rng.shuffle(labels)
    rare = pd.DataFrame({"x1":rng.normal(2.3*labels,1,n),
                         "x2":rng.normal(-1.7*labels,1,n),
                         "x3":rng.normal(0,1,n), "target":labels})

    # Numeric and categorical data; inject missingness after generating the label.
    x1, x2 = rng.normal(size=(2,n))
    segment = rng.choice(["A","B","C","D"], n)
    region = rng.choice(["north","south","west"],n)
    logits = 1.1*x1-.7*x2+1.2*(segment=="D")-.8*(region=="north")
    mixed = pd.DataFrame({"x1":x1,"x2":x2,"segment":segment,"region":region,
                          "target":rng.binomial(1,1/(1+np.exp(-logits)))})
    mixed.loc[rng.choice(n,n//12,replace=False),"x1"] = np.nan
    mixed.loc[rng.choice(n,n//15,replace=False),"segment"] = None

    # Draw non-negative token/event counts; appropriate for count-based NB.
    labels = np.arange(n)%2
    rng.shuffle(labels)
    rates = np.array([1.,4.,1.,4.,2.,2.])
    rates2 = np.array([4.,1.,4.,1.,2.,2.])
    counts = pd.DataFrame(rng.poisson(np.where(labels[:,None]==0,rates,rates2)),
                          columns=[f"count_{i}" for i in range(6)])
    counts["target"] = labels
    highdim = classify(features=24, informative=4, redundant=6, sep=1.3)

    # Correlation, nonlinear interactions and deliberately contaminated outcomes.
    x1,x2,x3 = rng.normal(size=(3,n))
    x4 = .97*x1 + rng.normal(0,.12,n)
    clean = 1.6*x1-1.1*x2+.7*x3+1.5*x1*x2+rng.normal(0,.40,n)
    y = clean.copy()
    outlier_ids = rng.choice(n,n//20,replace=False)
    y[outlier_ids] += rng.choice([-1,1],len(outlier_ids))*rng.uniform(6,12,len(outlier_ids))
    regression = pd.DataFrame({"x1":x1,"x2":x2,"x3":x3,"x4":x4,"target":y,
                               "is_outlier":np.isin(np.arange(n),outlier_ids).astype(int)})
    # GLM examples: positive conditional mean and count/positive support.
    x1,x2 = rng.normal(size=(2,n))
    mean = np.exp(.5+.5*x1-.3*x2)
    count_target = pd.DataFrame({"x1":x1,"x2":x2,"target":rng.poisson(mean)})
    positive_target = pd.DataFrame({"x1":x1,"x2":x2,"target":rng.gamma(4,mean/4)})
    compound = rng.poisson(mean)
    tweedie_target = pd.DataFrame({"x1":x1,"x2":x2,"target":rng.gamma(compound,1.0)})
    return {"linear":linear,"nonlinear":nonlinear,"multiclass":multiclass,
            "imbalanced":rare,"mixed":mixed,"count_features":counts,"high_dimensional":highdim,
            "regression":regression,"count_target":count_target,
            "positive_target":positive_target,"tweedie_target":tweedie_target}


def write_datasets(output_dir=DATA_DIR, n=240, seed=SEED):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    frames=generate(n,seed)
    for name,df in frames.items():
        df.to_csv(output_dir/f"{name}.csv",index=False,float_format="%.8f",lineterminator="\n")
    return frames


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n",type=int,default=240)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--output-dir",type=Path,default=DATA_DIR)
    a=p.parse_args()
    print(f"Wrote {len(write_datasets(a.output_dir,a.n,a.seed))} synthetic datasets")
