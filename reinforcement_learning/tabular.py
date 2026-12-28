"""Backward induction, model-free control and a learned tabular simulator."""

import numpy as np

from .envs import GAMMA, N, transition


def backup(q, s, a, model):
    nxt, r = model(s, a)
    return r + GAMMA * q[nxt].max()


def solve(model=transition):
    q = np.zeros((N + 1, 2))
    for s in reversed(range(N)):
        for a in range(2):
            q[s, a] = backup(q, s, a, model)
    return q


def generate(seed, episodes=80):
    rng = np.random.default_rng(seed)
    records = []
    optimal = solve()
    for episode in range(episodes):
        s = episode % 2 if episode < 4 else int(rng.integers(2))
        while s < N:
            a = int(rng.integers(2)) if rng.random() < 0.4 else int(optimal[s].argmax())
            if episode < 4:
                a = (s % 2) ^ (episode // 2)
            nxt, r = transition(s, a)
            records.append((episode, s, a, r, nxt, int(nxt == N)))
            s = nxt
    return np.array(records)


def world_model(records):
    """Fit deterministic state-action outcomes using logged transitions only."""
    model = {(int(s), int(a)): (int(nxt), r) for _, s, a, r, nxt, _ in records}
    if len(model) != 2 * N:
        raise ValueError("Incomplete state-action coverage")
    return solve(lambda s, a: model[s, a])


def control(method, seed, episodes):
    rng = np.random.default_rng(seed)
    q = np.zeros((N + 1, 2))
    visits = np.zeros_like(q)
    observed = {}
    curve = []
    for i in range(episodes):
        epsilon = max(0.08, 1 - i / (0.7 * episodes))

        def choose(s, eps=epsilon):
            return int(rng.integers(2)) if rng.random() < eps else int(q[s].argmax())

        s = int(rng.integers(2))
        a = choose(s)
        trajectory = []
        while s < N:
            nxt, r = transition(s, a)
            b = choose(nxt)
            trajectory.append((s, a, r))
            if method in ("q_learning", "sarsa", "dyna_q"):
                future = q[nxt, b] if method == "sarsa" else q[nxt].max()
                q[s, a] += 0.35 * (r + GAMMA * future - q[s, a])
                if method == "dyna_q":
                    observed[s, a] = (nxt, r)
                    keys = list(observed)
                    for _ in range(5):
                        j, k = keys[rng.integers(len(keys))]
                        dest, reward = observed[j, k]
                        q[j, k] += 0.35 * (reward + GAMMA * q[dest].max() - q[j, k])
            elif method != "monte_carlo":
                raise ValueError(method)
            s, a = nxt, b
        total = 0
        for s, a, r in reversed(trajectory):
            total = r + GAMMA * total
            if method == "monte_carlo":
                visits[s, a] += 1
                q[s, a] += (total - q[s, a]) / visits[s, a]
        curve.append(total)
    return q, curve
