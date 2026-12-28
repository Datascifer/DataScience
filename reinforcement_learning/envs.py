"""Small finite-horizon Gymnasium tasks. Time is part of the state."""

import gymnasium as gym
import numpy as np

N = 10
GAMMA = 0.95
EYE = np.eye(N + 1, dtype=np.float32)


def transition(s, a):
    """Five stops. Each delivery chooses a lane. Switching lanes costs 0.25."""
    stage, lane = divmod(s, 2)
    if not 0 <= s < N or a not in (0, 1):
        raise ValueError("Invalid state or action")
    reward = float(a == (0, 1, 1, 0, 1)[stage]) - 0.25 * (a != lane)
    return min(N, 2 * (stage + 1) + a), reward


class Courier(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (N + 1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.s = int(self.np_random.integers(2))
        return EYE[self.s].copy(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Unknown courier action")
        self.s, r = transition(self.s, int(action))
        return EYE[self.s].copy(), r, self.s == N, False, {}


class Level(gym.Env):
    """Drive a tank toward zero deviation over 20 control periods."""

    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)

    def obs(self):
        return np.array([self.level, self.remaining / 20], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.level = self.np_random.uniform(-1, 1)
        self.remaining = 20
        return self.obs(), {}

    def step(self, action):
        if self.remaining <= 0 or not self.action_space.contains(action):
            raise ValueError("Check action or reset")
        u = float(action[0])
        self.level = float(
            np.clip(self.level + 0.25 * u + self.np_random.normal(0, 0.025), -1, 1)
        )
        self.remaining -= 1
        return (
            self.obs(),
            -(self.level**2 + 0.02 * u**2),
            self.remaining == 0,
            False,
            {},
        )


def evaluate(env, policy, seeds):
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        total = 0.0
        for step in range(20):
            obs, r, terminal, truncated, _ = env.step(policy(obs))
            total += GAMMA**step * r
            if terminal or truncated:
                break
        scores.append(total)
    return float(np.mean(scores))
