"""Synthetic studies with known effects. Each column family represents a separate design."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import ttest_ind
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.sandbox.regression.gmm import IV2SLS
from statsmodels.stats.power import TTestIndPower


def generate(n=1200, seed=42, effect=2.0):
    if n < 100 or not np.isfinite(effect):
        raise ValueError("Need >=100 subjects and finite effect")
    rng = np.random.default_rng(seed)
    x, u, z, eps, err = rng.normal(size=(5, n))
    group = np.arange(n) % 12
    intercept = rng.normal(size=12)[group]
    a = rng.binomial(1, expit(0.65 * x))
    b = rng.binomial(1, 0.5, n)
    dose = z + u + eps
    before = x + err
    event = rng.exponential(np.exp(-0.5 * x))
    censor = rng.exponential(2, n)
    return pd.DataFrame(
        {
            "x": x,
            "group_id": group,
            "treated": a,
            "outcome": effect * a + x + np.sin(x) + eps,
            "arm": b,
            "response": effect * b + eps,
            "instrument": z,
            "dose": dose,
            "iv_y": effect * dose + u + err,
            "baseline": before,
            "followup": before + 1 + effect * a + eps,
            "duration": np.minimum(event, censor),
            "observed": (event <= censor).astype(int),
            "repeated": effect * x + intercept + eps,
        }
    )


def analyze(d, seed=42):
    X = d[["x"]].to_numpy()
    a, y = d.treated.to_numpy(), d.outcome.to_numpy()
    propensity = sm.Logit(a, sm.add_constant(X)).fit(disp=False).predict()
    if min(propensity.min(), 1 - propensity.max()) < 0.01:
        raise ValueError("Inspect overlap")
    residuals = []
    for target in (a, y):
        pred = np.empty(len(d))
        for train, test in KFold(5, shuffle=True, random_state=seed).split(X):
            model = RandomForestRegressor(
                n_estimators=40, min_samples_leaf=20, random_state=seed
            )
            pred[test] = model.fit(X[train], target[train]).predict(X[test])
        residuals.append(target - pred)
    v, w = residuals
    delta = d.followup - d.baseline
    iv = IV2SLS(d.iv_y, sm.add_constant(d.dose), sm.add_constant(d.instrument)).fit()
    mixed = sm.MixedLM.from_formula("repeated ~ x", groups="group_id", data=d).fit()
    if not mixed.converged:
        raise RuntimeError("Mixed model did not converge")
    cox = sm.PHReg(d.duration, X, status=d.observed).fit()
    gam = sm.GLMGam(
        y,
        sm.add_constant(a),
        smoother=sm.gam.BSplines(X, df=[8], degree=[3]),
        alpha=0.1,
    ).fit()
    return {
        "ipw": np.mean(a * y / propensity - (1 - a) * y / (1 - propensity)),
        "dml": v @ w / (v @ v),
        "did": delta[a == 1].mean() - delta[a == 0].mean(),
        "iv": iv.params["dose"],
        "mixed": mixed.params["x"],
        "cox_log_hr": cox.params[0],
        "gam": gam.params[1],
        "randomized": d.response[d.arm == 1].mean() - d.response[d.arm == 0].mean(),
    }


def experiment(seed=42, reps=1000):
    # Two-sided test for a standardized effect of 0.4 and equal allocation.
    n = int(
        np.ceil(TTestIndPower().solve_power(effect_size=0.4, alpha=0.05, power=0.8))
    )
    control, test = np.random.default_rng(seed).normal(size=(2, reps, n))
    return n, np.mean(
        ttest_ind(test + 0.4, control, axis=1, equal_var=False).pvalue < 0.05
    )


def run(out, **settings):
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = generate(**settings)
    d.to_csv(out / "subjects.csv", index=False)
    scores = pd.Series(analyze(d, settings["seed"]))
    scores.to_csv(out / "estimates.csv")
    km = SurvfuncRight(d.duration, d.observed)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    scores.drop("cox_log_hr").plot.barh(ax=ax[0], title="Estimated slopes and effects")
    ax[0].axvline(settings["effect"], color="black", ls="--")
    ax[1].step(np.r_[0, km.surv_times], np.r_[1, km.surv_prob], where="post")
    ax[1].set(xlabel="Time", ylabel="Survival", title="Kaplan-Meier")
    ax[2].scatter(d.x, d.outcome, c=d.treated, s=5)
    ax[2].set(xlabel="Covariate", ylabel="Outcome", title="Treatment groups")
    fig.tight_layout()
    fig.savefig(out / "study.png")
    plt.close(fig)
    print(scores, experiment(settings["seed"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=1200)
    p.add_argument("--effect", type=float, default=2)
    p.add_argument("--out", default="outputs/vi")
    run(**vars(p.parse_args()))
