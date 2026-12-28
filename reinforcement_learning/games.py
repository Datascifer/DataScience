"""Bernoulli bandits with paired potential rewards and two-player matrix games."""

import numpy as np


def bandit(method, seed, rounds=400):
    rng = np.random.default_rng(seed)
    contexts = rng.integers(2, size=rounds)
    payouts = rng.random((rounds, 3))
    counts = np.zeros((2, 3))
    wins = np.zeros_like(counts)
    regret = []
    for i, context in enumerate(contexts):
        row = context if method == "contextual_ucb" else 0
        n, w = counts[row], wins[row]
        if method == "thompson":
            a = rng.beta(1 + w, 1 + n - w).argmax()
        elif method in ("ucb", "contextual_ucb"):
            a = (
                np.argmin(n)
                if n.min() == 0
                else np.argmax(w / n + np.sqrt(2 * np.log(i + 1) / n))
            )
        else:
            raise ValueError(method)
        prob = np.array([[0.8, 0.5, 0.2], [0.2, 0.5, 0.8]])[context]
        n[a] += 1
        w[a] += payouts[i, a] < prob[a]
        regret.append(prob.max() - prob[a])
    return np.cumsum(regret)


def game(cooperative, seed, rounds=400):
    """Independent action-value learners receive simultaneous feedback."""
    rng = np.random.default_rng(seed)
    q = np.zeros((2, 2))
    history = []
    for _ in range(rounds):
        moves = [
            rng.integers(2) if rng.random() < 0.2 else values.argmax() for values in q
        ]
        r = 1 if moves[0] == moves[1] else -1
        rewards = (r, r if cooperative else -r)
        for i, a in enumerate(moves):
            q[i, a] += 0.1 * (rewards[i] - q[i, a])
        history.append((*moves, *rewards))
    return np.array(history)
