import numpy as np
from scipy.special import rel_entr


def run(seed, out):
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, 40)
    a = np.exp(-((x + 0.5) ** 2))
    b = np.exp(-((x - 0.5) ** 2))
    a /= a.sum()
    b /= b.sum()
    cost = (x[:, None] - x) ** 2
    kernel = np.exp(-cost / 0.25)
    v = np.ones_like(x)
    for _ in range(200):
        u = a / (kernel @ v)
        v = b / (kernel.T @ u)
    plan = u[:, None] * kernel * v
    tensor = rng.normal(size=(6, 5, 4))
    gram = np.einsum("ijk,ljk->il", tensor, tensor)
    np.savez(out / "transport.npz", plan=plan, gram=gram)
    return {
        "kl": float(rel_entr(a, b).sum()),
        "cost": float((plan * cost).sum()),
        "independent_cost": float(a @ cost @ b),
        "marginal_error": max(abs(plan.sum(1) - a).max(), abs(plan.sum(0) - b).max()),
        "gram_min_eigenvalue": float(np.linalg.eigvalsh(gram).min()),
    }, ("Source location", "Conditional destination", x, (plan @ x) / a, a)
