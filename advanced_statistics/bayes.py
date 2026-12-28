"""Hierarchical random intercept model. Short chains only exercise the code path."""

import sys
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm

from .study import generate


def sample(method="nuts", draws=1000, seed=42):
    d = generate(240, seed)
    with pm.Model():
        slope = pm.Normal("slope", 0, 3)
        scale = pm.HalfNormal("scale", 1)
        offsets = pm.Normal("offsets", 0, 1, shape=12)
        pm.Normal(
            "obs",
            slope * d.x.to_numpy() + scale * offsets[d.group_id.to_numpy()],
            1,
            observed=d.repeated.to_numpy(),
        )
        step = {"nuts": pm.NUTS, "hmc": pm.HamiltonianMC, "metropolis": pm.Metropolis}[
            method
        ]()
        fit = pm.sample(
            draws,
            tune=draws,
            step=step,
            chains=4,
            cores=1,
            random_seed=seed,
            progressbar=False,
        )
    folder = Path("outputs/vi") / method
    folder.mkdir(exist_ok=True, parents=True)
    summary = az.summary(fit)
    summary.to_csv(folder / "diagnostics.csv")
    az.plot_trace(fit, var_names=["slope", "scale"])[0, 0].figure.savefig(
        folder / "trace.png"
    )
    assert np.isfinite(fit.posterior.slope.values).all()
    print(
        summary.loc["slope"],
        "divergences",
        int(fit.sample_stats.diverging.sum())
        if "diverging" in fit.sample_stats
        else "N/A",
    )
    return fit


if __name__ == "__main__":
    sample(sys.argv[1], int(sys.argv[2]))
