"""Run paired evaluations and save per-seed records, checkpoints and figures."""

import argparse
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .envs import Courier, Level, N, evaluate
from .games import bandit, game
from .neural import SB, policy, reference, train
from .tabular import control, generate, solve, world_model


def greedy(q):
    return lambda x: int(q[x.argmax()].argmax())


def experiment(out, seed, steps, episodes):
    directory = out / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    samples = generate(seed)
    np.savetxt(
        directory / "offline.csv",
        samples,
        delimiter=",",
        header="episode,state,action,reward,next_state,terminal",
        comments="",
        fmt="%g",
    )
    seeds = range(100000, 100032)
    rows = []
    curves = {}

    def score(method, act, continuous=False):
        task = "level" if continuous else "courier"
        value = evaluate(Level() if continuous else Courier(), act, seeds)
        rows.append((seed, task, method, "return", value))

    score("idle", lambda _: np.zeros(1, dtype=np.float32), True)
    score("always_left", lambda _: 0)
    score("optimal", greedy(solve()))
    score("learned_model", greedy(world_model(samples)))
    for name in ["q_learning", "sarsa", "monte_carlo", "dyna_q"]:
        q, curve = control(name, seed, episodes)
        curves[name] = curve
        np.save(directory / (name + ".npy"), q)
        score(name, greedy(q))
    for name in ["dqn", "double_dqn", "dueling_dqn", "reinforce", "bc", "cql"]:
        net = train(name, seed, steps, samples if name in ("bc", "cql") else None)
        torch.save(net.state_dict(), directory / (name + ".pt"))
        score(name, policy(net))
    for name in SB:
        score(
            name,
            reference(name, seed, steps, directory / name),
            name in ("ddpg", "td3", "sac"),
        )
    for name in ["ucb", "thompson", "contextual_ucb"]:
        regret = bandit(name, seed)
        curves[name] = regret
        rows.append((seed, "bandit", name, "pseudo_regret", float(regret[-1])))
    for coop in [True, False]:
        name = "cooperative" if coop else "competitive"
        log = game(coop, seed)
        np.savetxt(
            directory / (name + ".csv"),
            log,
            fmt="%d",
            delimiter=",",
            header="a,b,reward_a,reward_b",
            comments="",
        )
        for player in range(2):
            rows.append(
                (
                    seed,
                    name,
                    "player_" + str(player),
                    "mean_reward",
                    float(log[:, 2 + player].mean()),
                )
            )
    np.savez(directory / "curves.npz", **curves)
    return rows


def plot(out, seeds, summary):
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    for i, task in enumerate(["courier", "level"]):
        rows = [r for r in summary if r[0] == task]
        labels = [r[1] for r in rows]
        axes[0, i].barh(
            labels, [r[3] for r in rows], xerr=[r[4] for r in rows], color="#24756f"
        )
        axes[0, i].set_title(task + " · discounted return ± seed SD")
    for ax, names, title in [
        (
            axes[1, 0],
            ["q_learning", "sarsa", "monte_carlo", "dyna_q"],
            "Courier · 10-episode mean training return",
        ),
        (
            axes[1, 1],
            ["ucb", "thompson", "contextual_ucb"],
            "Bandits · cumulative pseudo-regret",
        ),
    ]:
        for name in names:
            lines = []
            for seed in seeds:
                with np.load(out / str(seed) / "curves.npz") as data:
                    lines.append(data[name])
            avg = np.mean(lines, axis=0)
            smooth = len(names) == 4
            ax.plot(
                np.arange(10, len(avg) + 1) if smooth else np.arange(1, len(avg) + 1),
                np.convolve(avg, np.ones(10) / 10, "valid") if smooth else avg,
                label=name,
            )
        ax.legend()
        ax.set(title=title, xlabel="Episodes" if len(names) == 4 else "Rounds")
    policies = np.stack(
        [solve()[:N].argmax(1)]
        + [np.load(out / str(s) / "q_learning.npy")[:N].argmax(1) for s in seeds]
    )
    ax = axes[2, 0]
    ax.imshow(policies, aspect="auto", cmap="Blues", vmin=-0.3, vmax=1.2)
    ax.set_yticks(range(len(seeds) + 1), ["Optimal", *map(str, seeds)])
    ax.set_xticks(range(N))
    ax.set(title="Q-learning policy · light = left, dark = right", xlabel="State")
    for task in ["cooperative", "competitive"]:
        reward = np.mean(
            [
                np.loadtxt(out / str(s) / (task + ".csv"), delimiter=",", skiprows=1)[
                    :, 2
                ]
                for s in seeds
            ],
            axis=0,
        )
        axes[2, 1].plot(
            np.arange(20, len(reward) + 1),
            np.convolve(reward, np.ones(20) / 20, "valid"),
            label=task,
        )
    axes[2, 1].set(title="Player 0 · 20-round mean reward", xlabel="Rounds")
    axes[2, 1].legend()
    fig.savefig(out / "overview.png")
    plt.close(fig)


def run(out="outputs/ix", seeds=(11, 23, 42), steps=400, episodes=250, track=False):
    if (
        steps < 40
        or steps % 20
        or episodes < 10
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(s < 0 or s >= 100000 for s in seeds)
    ):
        raise ValueError(
            "Use distinct training seeds 0..99999, >=10 episodes and >=40 steps divisible by 20"
        )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = [row for seed in seeds for row in experiment(out, seed, steps, episodes)]
    with sqlite3.connect(out / "runs.db") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS results (seed INTEGER,task TEXT,agent TEXT,metric TEXT,value REAL,steps INTEGER,episodes INTEGER)"
        )
        db.executemany(
            "INSERT INTO results VALUES(?,?,?,?,?,?,?)",
            [(*row, steps, episodes) for row in rows],
        )
    summary = []
    for task, name, metric in sorted({r[1:4] for r in rows}):
        vals = [r[4] for r in rows if r[1:4] == (task, name, metric)]
        summary.append((task, name, metric, float(np.mean(vals)), float(np.std(vals))))
    np.savetxt(
        out / "summary.csv",
        summary,
        fmt="%s",
        delimiter=",",
        header="task,agent,metric,mean,sd",
        comments="",
    )
    plot(out, seeds, summary)
    if track:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str((out / "tracking.db").resolve()))
        with mlflow.start_run():
            mlflow.log_params(
                {"seeds": str(seeds), "steps": steps, "episodes": episodes}
            )
            mlflow.log_metrics(
                {
                    f"{task}.{name}.{metric}": mean
                    for task, name, metric, mean, _ in summary
                }
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 42])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--episodes", type=int, default=250)
    p.add_argument("--out", default="outputs/ix")
    p.add_argument("--track", action="store_true")
    run(**vars(p.parse_args()))
