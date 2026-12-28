"""PyTorch value and policy objectives, plus Stable-Baselines3 reference runs."""

from copy import deepcopy

import numpy as np
import torch as t
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from torch import nn
from torch.nn import functional as F

from .envs import GAMMA, Courier, Level, N


class QNet(nn.Module):
    def __init__(self, dueling=False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(N + 1, 32), nn.ReLU())
        self.actions = nn.Linear(32, 2)
        self.value = nn.Linear(32, 1) if dueling else None

    def forward(self, x):
        h = self.body(x)
        a = self.actions(h)
        return a if self.value is None else self.value(h) + a - a.mean(-1, keepdim=True)


def target_values(online, target, double):
    return (
        target.gather(1, online.argmax(1, keepdim=True)).flatten()
        if double
        else target.max(1).values
    )


def loss_fn(method, net, target, batch):
    _, s, a, r, nxt, done = batch.T
    encode = lambda v: F.one_hot(v.long(), N + 1).float()
    q = net(encode(s))
    if method == "bc":
        return F.cross_entropy(q, a.long())
    selected = q.gather(1, a.long()[:, None]).flatten()
    with t.no_grad():
        obs = encode(nxt)
        future = target_values(net(obs), target(obs), method == "double_dqn")
        y = r + GAMMA * (1 - done) * future
    loss = F.smooth_l1_loss(selected, y)
    if method == "cql":
        loss += 0.2 * (q.logsumexp(1) - selected).mean()
    return loss


def update(opt, loss):
    opt.zero_grad()
    if not t.isfinite(loss):
        raise ValueError("Nonfinite objective")
    loss.backward()
    opt.step()


def policy(net):
    @t.no_grad()
    def act(x):
        return int(net(t.as_tensor(x)).argmax())

    return act


def train(method, seed, steps, records=None):
    if method not in ("dqn", "double_dqn", "dueling_dqn", "bc", "cql", "reinforce"):
        raise ValueError(method)
    offline = method in ("bc", "cql")
    if offline != (records is not None):
        raise ValueError("Only offline methods require records")
    rng = np.random.default_rng(seed)
    t.manual_seed(seed)
    net = QNet(method == "dueling_dqn")
    target = deepcopy(net)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    replay = [] if not offline else records.tolist()
    if offline and len(replay) < 16:
        raise ValueError("Offline training needs at least 16 transitions")
    env = None if offline else Courier()
    if env is not None:
        obs, _ = env.reset(seed=seed)
    log_probs = []
    rewards = []
    for i in range(steps):
        if not offline:
            if method == "reinforce":
                dist = t.distributions.Categorical(logits=net(t.tensor(obs)))
                a = dist.sample()
                log_probs.append(dist.log_prob(a))
                a = int(a)
            else:
                a = (
                    int(rng.integers(2))
                    if rng.random() < max(0.1, 1 - 1.5 * i / steps)
                    else policy(net)(obs)
                )
            nxt, r, end, cut, _ = env.step(a)
            if method == "reinforce":
                rewards.append(r)
                if end or cut:
                    g = 0.0
                    terms = []
                    for j in reversed(range(len(rewards))):
                        g = rewards[j] + GAMMA * g
                        terms.append(-(GAMMA**j) * log_probs[j] * g)
                    update(opt, sum(terms))
                    rewards.clear()
                    log_probs.clear()
            else:
                replay.append((0, int(obs.argmax()), a, r, int(nxt.argmax()), int(end)))
            obs = env.reset()[0] if end or cut else nxt
        if method != "reinforce" and len(replay) >= 16:
            batch = t.tensor(
                [replay[j] for j in rng.integers(len(replay), size=32)], dtype=t.float32
            )
            update(opt, loss_fn(method, net, target, batch))
            if (i + 1) % 25 == 0:
                target.load_state_dict(net.state_dict())
    return net


SB = {"ppo": PPO, "a2c": A2C, "ddpg": DDPG, "td3": TD3, "sac": SAC}


def reference(method, seed, steps, path):
    discrete = method in ("ppo", "a2c")
    env = Courier() if discrete else Level()
    params = (
        {"n_steps": 20}
        if discrete
        else {
            "buffer_size": 5000,
            "learning_starts": 32,
            "batch_size": 32,
            "train_freq": 1,
            "gradient_steps": 1,
        }
    )
    if method == "ppo":
        params.update(batch_size=20, n_epochs=3)
    if method in ("td3", "ddpg"):
        params["action_noise"] = NormalActionNoise(np.zeros(1), np.array([0.15]))
    model = SB[method](
        "MlpPolicy",
        env,
        seed=seed,
        gamma=GAMMA,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        **params,
    )
    model.learn(total_timesteps=steps)
    model.save(path)
    restored = SB[method].load(path, device="cpu")
    obs = env.reset(seed=seed)[0]
    np.testing.assert_allclose(
        model.predict(obs, deterministic=True)[0],
        restored.predict(obs, deterministic=True)[0],
    )
    env.close()
    return lambda x: restored.predict(x, deterministic=True)[0]
