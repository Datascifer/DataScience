"""Synthetic returns only. Static long-only minimum variance and AR(1)."""

import numpy as np
from scipy.optimize import minimize


def run(seed, out):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(480, 4)) * np.array([0.01, 0.02, 0.025, 0.016]) + rng.normal(
        0, 0.008, (480, 1)
    )
    for i in range(1, len(r)):
        r[i] += 0.2 * r[i - 1]
    train, test = r[:320], r[320:]
    cov = np.cov(train.T)
    equal = np.ones(4) / 4
    result = minimize(
        lambda w: 1e4 * w @ cov @ w,
        equal,
        bounds=[(0, 1)] * 4,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x
    actual = test @ w
    past = train @ w
    beta = np.linalg.lstsq(np.c_[np.ones(319), past[:-1]], past[1:], rcond=None)[0]
    pred = beta[0] + beta[1] * np.r_[past[-1], actual[:-1]]
    loss = -actual
    var = np.quantile(loss, 0.95)
    np.savez(out / "synthetic_returns.npz", returns=r, weights=w)
    return {
        "weight_sum": w.sum(),
        "volatility": actual.std(),
        "equal_vol": (test @ equal).std(),
        "var95": var,
        "es95": loss[loss >= var].mean(),
        "ar_rmse": np.sqrt(np.mean((actual - pred) ** 2)),
        "zero_rmse": np.sqrt(np.mean(actual**2)),
    }, ("One-step forecast", "Realized return", pred, actual, np.arange(len(test)))
