import numpy as np
from dowhy import CausalModel

from .study import generate


def adjusted():
    d = generate()
    d["curve"] = np.sin(d.x)
    model = CausalModel(
        data=d[["treated", "outcome", "x", "curve"]],
        treatment="treated",
        outcome="outcome",
        common_causes=["x", "curve"],
    )
    estimand = model.identify_effect()
    return model.estimate_effect(
        estimand, method_name="backdoor.linear_regression"
    ).value


if __name__ == "__main__":
    value = adjusted()
    print(value)
    assert abs(value - 2) < 0.25
