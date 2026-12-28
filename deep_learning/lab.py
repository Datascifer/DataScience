"""One optimization step per architecture. These are smoke runs, not benchmarks."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch as t
from torch import nn
from torch.nn import functional as F

from .data import fixtures
from .models import Graph, Language, Sequence, Vision, dense


def update(model, loss, opt=None):
    if opt is None:
        opt = t.optim.Adam(model.parameters())
    opt.zero_grad()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    if not t.isfinite(loss) or norm <= 0:
        raise ValueError("Invalid loss or gradient")
    opt.step()
    return loss.item()


def run(seed=42, n=64):
    t.manual_seed(seed)
    d = fixtures(seed, n)
    x, y = d["x"], d["y"]
    rows = []

    def record(name, m, start, value):
        rows.append(
            {
                "model": name,
                "loss": value,
                "parameters": sum(p.numel() for p in m.parameters()),
                "seconds": perf_counter() - start,
            }
        )

    def fit(name, m, objective):
        start = perf_counter()
        record(name, m, start, update(m, objective(m)))

    start = perf_counter()
    linear = nn.Linear(8, 1)
    margin = (2 * y - 1) * linear(x).flatten()
    loss = update(
        linear, F.relu(-margin).mean(), t.optim.SGD(linear.parameters(), lr=0.1)
    )
    record("perceptron", linear, start, loss)
    fit("mlp", dense(8, 2), lambda m: F.cross_entropy(m(x), y))
    for k in [
        "cnn",
        "vgg",
        "resnet",
        "efficientnet",
        "vit",
        "cnn_lstm",
        "cnn_transformer",
        "cnn_attention",
    ]:
        fit(k, Vision(k), lambda m: F.cross_entropy(m(d["images"]), d["classes"]))
    seq = d["sequence"]
    for k in ["rnn", "lstm", "gru", "tcn"]:
        fit(k, Sequence(k), lambda m: F.mse_loss(m(seq[:, :-1]), seq[:, 1:]))
    tokens = d["tokens"]
    for k in ["attention", "encoder"]:
        fit(k, Language(k), lambda m: F.cross_entropy(m(tokens), d["text_label"]))
    fit(
        "decoder",
        Language("decoder"),
        lambda m: F.cross_entropy(m(tokens[:, :-1]).transpose(1, 2), tokens[:, 1:]),
    )
    fit(
        "seq2seq",
        Language("seq2seq"),
        lambda m: F.cross_entropy(
            m(tokens[:, 8:-1], tokens[:, :8]).transpose(1, 2), tokens[:, 9:]
        ),
    )
    for k in ["gcn", "gat", "sage"]:
        fit(
            k,
            Graph(k),
            lambda m: F.cross_entropy(
                m(d["nodes"], d["edges"])[: n // 2], d["group"][: n // 2]
            ),
        )
    fit(
        "autoencoder",
        nn.Sequential(dense(8, 4), dense(4, 8)),
        lambda m: F.mse_loss(m(x), x),
    )

    def vae(m):
        mu, lv = m[0](x).chunk(2, 1)
        recon = m[1](mu + t.randn_like(mu) * (0.5 * lv).exp())
        return (
            (x - recon).square().sum(1) + 0.5 * (mu.square() + lv.exp() - 1 - lv).sum(1)
        ).mean()

    fit("vae", nn.ModuleList([dense(8, 8), dense(4, 8)]), vae)

    def contrast(m):
        a, b = [F.normalize(m(x + 0.1 * t.randn_like(x))) for _ in range(2)]
        return F.cross_entropy(a @ b.T / 0.2, t.arange(n))

    fit("contrastive", dense(8, 8), contrast)
    start = perf_counter()
    context = dense(4, 8)
    target = deepcopy(context).requires_grad_(False)
    model = nn.Sequential(context, dense(8, 8))
    opt = t.optim.Adam(model.parameters())
    for _ in range(3):
        loss = update(model, F.mse_loss(model(x[:, :4]), target(x[:, 4:])), opt)
        with t.no_grad():
            for p, q in zip(target.parameters(), context.parameters()):
                p.lerp_(q, 0.05)
    record("jepa", model, start, loss)
    for conditional in (False, True):
        start = perf_counter()
        c = F.one_hot(y, 2).float() if conditional else x[:, :0]
        gen, disc = dense(4 + c.size(1), 8), dense(8 + c.size(1), 1)
        fake = gen(t.cat([t.randn(n, 4), c], 1))

        def score(z, disc=disc, c=c):
            return disc(t.cat([z, c], 1))

        update(disc, (F.softplus(-score(x)) + F.softplus(score(fake.detach()))).mean())
        disc.requires_grad_(False)
        value = update(gen, F.softplus(-score(fake)).mean())
        record(
            "cgan" if conditional else "gan", nn.ModuleList([gen, disc]), start, value
        )

    def diffusion(m):
        step = t.randint(100, (n, 1))
        alpha = (1 - t.linspace(0.0001, 0.02, 100)).cumprod(0)[step]
        eps = t.randn_like(x)
        noisy = alpha.sqrt() * x + (1 - alpha).sqrt() * eps
        return F.mse_loss(m(t.cat([noisy, step / 99], 1)), eps)

    fit("diffusion", dense(9, 8), diffusion)

    def physics(m):
        time = d["time"].requires_grad_()
        u = m(time)
        du = t.autograd.grad(u.sum(), time, create_graph=True)[0]
        return (du + u).square().mean() + (u[0] - 1).square().mean()

    fit("pinn", nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)), physics)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    Path("outputs/vii").mkdir(exist_ok=True, parents=True)
    report = run()
    print(report)
    report.to_csv("outputs/vii/models.csv", index=False)
