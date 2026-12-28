"""Local closed tool registry with explicit permissions and an audit trail."""

import json

import numpy as np


class Agent:
    def __init__(self, values, allowed):
        self.values = values
        self.allowed = frozenset(allowed)
        self.history = []

    def call(self, tool, n):
        ok = (
            tool in ("mean", "max")
            and tool in self.allowed
            and type(n) is int
            and 0 < n <= len(self.values)
        )
        self.history.append({"tool": tool, "count": n, "allowed": ok})
        if not ok:
            raise PermissionError("Unsupported operation or missing approval")
        return float({"mean": np.mean, "max": np.max}[tool](self.values[:n]))


def run(seed, out):
    values = np.random.default_rng(seed).normal(size=64)
    analyst = Agent(values, ["mean"])
    reviewer = Agent(values, ["max"])
    results = []
    for n in range(1, 65):
        proposal = analyst.call("mean", n)
        ceiling = reviewer.call("max", n)
        results.append((proposal, ceiling))
    try:
        analyst.call("max", 4)
    except PermissionError:
        pass
    (out / "audit.json").write_text(
        json.dumps({"analyst": analyst.history, "reviewer": reviewer.history})
    )
    results = np.array(results)
    return {
        "denials": sum(not v["allowed"] for v in analyst.history),
        "violations": int((results[:, 0] > results[:, 1]).sum()),
    }, ("Observations", "Running mean", np.arange(1, 65), results[:, 0], results[:, 1])


def approve_export(agent, path, confirm=input):
    """Explicit local approval for an exclusive-create audit export."""
    if (
        confirm(f"Export {len(agent.history)} events to {path}? Type APPROVE ").strip()
        != "APPROVE"
    ):
        return False
    with open(path, "x", encoding="utf8") as file:
        json.dump(agent.history, file)
    return True
