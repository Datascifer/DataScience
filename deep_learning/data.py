"""Seeded, in-memory tensor fixtures."""

import argparse
from pathlib import Path

import torch as t


def fixtures(seed=42, n=128, noise=0.15, width=8, steps=16, size=16, imbalance=0.0):
    if min(n, width, steps, size) < 4 or size % 4 or noise < 0:
        raise ValueError("Check dimensions, image size multiple of four, and noise")
    g = t.Generator().manual_seed(seed)

    def rand(*s):
        return t.randn(*s, generator=g)

    x = rand(n, width)
    x[:, -1] = x[:, 0] + 0.05 * rand(n)
    labels = (x[:, 0] * x[:, 1] + x[:, 2] + noise * rand(n) > imbalance).long()
    classes = t.randint(2, (n,), generator=g)
    grid = t.arange(size)
    lines = (grid[None, :] - t.randint(1, size - 1, (n, 1), generator=g)).abs() < 2
    images = t.where(
        classes[:, None, None].bool(), lines[:, :, None], lines[:, None, :]
    ).float()
    images = images[:, None] + noise * rand(n, 1, size, size)
    phase = rand(n, 1) + t.arange(steps + 1) * 0.4
    seq = t.stack([phase.sin(), (2 * phase).cos()], -1) + noise * rand(n, steps + 1, 2)
    anomaly = t.rand(n, steps + 1, generator=g) < 0.04
    seq[:, :, 0] += 3 * anomaly
    tokens = t.randint(16, (n, steps + 1), generator=g)
    tokens[:, 1::2] = (tokens[:, 0:-1:2] + 1) % 16
    group = t.arange(n) % 2
    edges = t.rand(n, n, generator=g) < t.where(group[:, None] == group, 0.25, 0.025)
    edges = edges.triu(1)
    edges = edges | edges.T
    nodes = rand(n, width) + group[:, None] * 0.4
    time = t.linspace(0, 1, n)[:, None]
    return {
        "x": x,
        "y": labels,
        "images": images,
        "classes": classes,
        "sequence": seq,
        "anomaly": anomaly,
        "tokens": tokens,
        "text_label": (tokens == 3).any(1).long(),
        "nodes": nodes,
        "edges": edges,
        "group": group,
        "time": time,
        "solution": t.exp(-time),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key, value in [
        ("seed", 42),
        ("n", 128),
        ("noise", 0.15),
        ("width", 8),
        ("steps", 16),
        ("size", 16),
        ("imbalance", 0.0),
    ]:
        p.add_argument("--" + key, type=type(value), default=value)
    Path("outputs/vii").mkdir(exist_ok=True, parents=True)
    t.save(fixtures(**vars(p.parse_args())), "outputs/vii/fixtures.pt")


def link_split(edges, seed=42):
    """Hold out matched positive and negative undirected pairs before message passing."""
    g = t.Generator().manual_seed(seed)
    pos = edges.triu(1).nonzero()
    neg = (~edges).triu(1).nonzero()
    n = min(len(pos) // 5, len(neg))
    if n == 0:
        raise ValueError("Need five edges and a non-edge")
    held = pos[t.randperm(len(pos), generator=g)[:n]]
    controls = neg[t.randperm(len(neg), generator=g)[:n]]
    train = edges.clone()
    i, j = held.T
    train[i, j] = train[j, i] = False
    return train, t.cat([held, controls]), t.cat([t.ones(n), t.zeros(n)])
