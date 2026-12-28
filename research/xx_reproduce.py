"""Independent repetitions on a separate benchmark, with paired uncertainty."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def run(seed, out):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(30):
        x = rng.uniform(-2, 2, (240, 1))
        y = x[:, 0] ** 2 + 0.4 * rng.normal(size=len(x))
        values = []
        for degree in (1, 2):
            model = make_pipeline(PolynomialFeatures(degree), Ridge()).fit(
                x[:160], y[:160]
            )
            values.append(mean_squared_error(y[160:], model.predict(x[160:])))
        rows.append(values)
    a, b = np.array(rows).T
    np.savetxt(
        out / "paired.csv", rows, delimiter=",", header="linear,quadratic", comments=""
    )
    boot = rng.choice(a - b, (2000, len(a))).mean(1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "linear": a.mean(),
        "quadratic": b.mean(),
        "low": low,
        "high": high,
        "delta": (a - b).mean(),
    }, ("Linear MSE", "Quadratic MSE", a, b, np.arange(30))
