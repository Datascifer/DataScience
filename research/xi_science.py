"""Analytic heat modes, numerical integration and small differentiable solvers."""

import numpy as np
import torch as t
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import differential_evolution
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from torch import nn


class FourierBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(t.randn(5, dtype=t.cfloat) * 0.1)
        self.local = nn.Linear(1, 1)

    def forward(self, x):
        spectrum = t.fft.rfft(x)
        out = t.zeros_like(spectrum)
        out[:, :5] = spectrum[:, :5] * self.kernel
        return t.fft.irfft(out, n=x.size(1)) + self.local(x.unsqueeze(-1)).squeeze(-1)


def fit(module, objective, steps=100):
    optimizer = t.optim.Adam(module.parameters(), lr=0.03)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        optimizer.step()
    return loss.item()


def run(seed, out):
    descriptive(out)
    rng = np.random.default_rng(seed)
    t.manual_seed(seed)
    time = np.linspace(0, 1, 64)
    y = np.exp(-time)
    grid = t.tensor(time, dtype=t.float32).reshape(-1, 1).requires_grad_()
    pinn = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def residual():
        u = pinn(grid)
        du = t.autograd.grad(u.sum(), grid, create_graph=True)[0]
        return ((du + u) ** 2).mean() + (u[0, 0] - 1) ** 2

    fit(pinn, residual, 200)
    prediction = pinn(grid).detach().numpy().ravel()
    field = nn.Linear(1, 1, bias=False)

    def trajectory():
        u = t.ones(1)
        states = [u]
        for _ in range(63):
            u = u + field(u) / 63
            states.append(u)
        return t.cat(states)

    fit(field, lambda: (trajectory()[:40] - t.tensor(y[:40])).square().mean(), 150)
    k = np.arange(1, 5)
    basis = np.sin(np.outer(k, 2 * np.pi * np.arange(32) / 32))
    weights = rng.normal(size=(100, 4))
    x = t.tensor(weights @ basis, dtype=t.float32)
    heat = t.tensor((weights * np.exp(-0.1 * k * k)) @ basis, dtype=t.float32)
    operator = FourierBlock()
    fit(operator, lambda: (operator(x[:80]) - heat[:80]).square().mean(), 150)
    gp = GaussianProcessRegressor(kernel=RBF(0.4), optimizer=None).fit(
        time[::4, None], y[::4]
    )
    # Sparse symbolic search over monomials for dy/dt.
    dy = np.gradient(y, time)
    powers = [np.ones_like(y), y, y**2]
    candidates = [np.dot(f, dy) / np.dot(f, f) for f in powers]
    best = np.argmin([np.mean((dy - c * f) ** 2) for c, f in zip(candidates, powers)])
    rate = differential_evolution(
        lambda z: np.mean((np.exp(-z[0] * time) - y) ** 2), [(0, 2)], seed=seed
    ).x[0]
    pend = solve_ivp(lambda _, v: [v[1], -np.sin(v[0])], [0, 1], [0.5, 0], t_eval=time)
    # Ornstein-Uhlenbeck, logistic map, logistic growth and harmonic energy.
    paths = np.zeros((64, 100))
    chaos = [0.2]
    for i in range(1, 64):
        paths[i] = paths[i - 1] * (1 - 1 / 63) + 0.1 * rng.normal(size=100) / np.sqrt(
            63
        )
        chaos.append(3.9 * chaos[-1] * (1 - chaos[-1]))
    # Periodic upwind transport and a linear state-space oscillator.
    fluid = x[0].numpy()
    for _ in range(10):
        fluid = 0.8 * fluid + 0.2 * np.roll(fluid, 1)
    state = np.array([1.0, 0.0])
    energy = []
    for _ in time:
        state = np.array([[1, 1 / 63], [-1 / 63, 1]]) @ state
        energy.append(state @ state / 2)
    # Arrival and departure events for a single-server queue.
    arrivals = np.cumsum(rng.exponential(1, 64))
    finish = 0
    wait = []
    for arrival in arrivals:
        wait.append(max(0, finish - arrival))
        finish = max(finish, arrival) + rng.exponential(0.8)
    agents = rng.normal(size=24)
    for _ in range(8):
        agents = 0.75 * agents + 0.25 * np.roll(agents, 1)
    np.savez(
        out / "science.npz",
        heat=heat.numpy(),
        initial=x.numpy(),
        fluid=fluid,
        oscillator_energy=energy,
        pendulum=pend.y,
        chaos=chaos,
        growth=1 / (1 + 9 * y),
        paths=paths,
        wait=wait,
        agents=agents,
    )
    boot = rng.choice(paths[-1], (500, 100)).mean(1)
    metrics = {
        "integral_error": abs(np.trapezoid(y, time) - (1 - np.exp(-1))),
        "interpolation_error": max(abs(CubicSpline(time[::3], y[::3])(time) - y)),
        "pinn_mae": np.mean(abs(prediction - y)),
        "ode_mae": np.mean(abs(trajectory().detach().numpy()[40:] - y[40:])),
        "fourier_mse": (operator(x[80:]) - heat[80:]).square().mean().item(),
        "identity_mse": (x[80:] - heat[80:]).square().mean().item(),
        "gp_mae": np.mean(abs(gp.predict(time[:, None]) - y)),
        "symbolic_power": int(best),
        "symbolic_coefficient": candidates[best],
        "rate": rate,
        "bootstrap_width": np.ptp(np.quantile(boot, [0.025, 0.975])),
        "sensitivity": -np.exp(-rate),
    }
    return metrics, ("Time", "PINN solution", time, prediction, y)


def descriptive(out):
    """Public flower measurements and a synthetic elliptical imaging phantom."""
    import matplotlib.pyplot as plt
    from skimage.data import shepp_logan_phantom
    from sklearn.datasets import load_iris

    iris = load_iris()
    phantom = shepp_logan_phantom()
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for i, name in enumerate(iris.target_names):
        group = iris.data[iris.target == i]
        ax[0].scatter(group[:, 2], group[:, 3], label=name)
    ax[0].legend()
    ax[0].set(xlabel=iris.feature_names[2], ylabel=iris.feature_names[3])
    ax[1].imshow(phantom, cmap="gray")
    ax[1].contour(phantom, levels=[0.3], colors="orange")
    ax[1].set_title("Shepp–Logan phantom · 0.3 contour")
    fig.savefig(out / "descriptive.png")
    plt.close(fig)
