"""Joint embeddings for moving dots with EMA targets and variance checks."""

from copy import deepcopy

import torch as t
from torch import nn
from torch.nn import functional as F


def run(seed, out):
    t.manual_seed(seed)
    # Partition unique trajectories before resampling within each split.
    cases = t.cartesian_prod(
        t.arange(2, 6), t.arange(2, 6), t.tensor([-1, 1]), t.tensor([-1, 1])
    )
    cases = cases[t.randperm(len(cases))]
    sampled = t.cat([cases[:48].repeat(4, 1), cases[48:].repeat(4, 1)])
    pos, delta = sampled[:, :2], sampled[:, 2:]

    def frame(p):
        return F.one_hot(p[:, 0] * 8 + p[:, 1], 64).float()

    x, y, z = [frame(pos + i * delta) for i in (-1, 0, 1)]
    enc = nn.Linear(64, 12)
    teacher = deepcopy(enc).requires_grad_(False)
    video = nn.Sequential(nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 12))
    image = nn.Linear(12, 12)
    multimodal = nn.Linear(14, 12)
    opt = t.optim.Adam(
        nn.ModuleList([enc, video, image, multimodal]).parameters(), lr=0.005
    )
    mask = (t.arange(64) % 2).float()
    for _ in range(160):
        opt.zero_grad()
        h = enc(y[:192])
        future = teacher(z[:192])
        pred = video(t.cat([enc(x[:192]), h], 1))
        joint = multimodal(t.cat([h, delta[:192].float()], 1))
        patches = image(enc(y[:192] * mask))
        energy = (pred - future).square().mean()
        loss = (
            energy
            + F.mse_loss(joint, future)
            + F.mse_loss(patches, teacher(y[:192] * (1 - mask)))
            + F.relu(0.1 - h.std(0)).mean()
        )
        loss.backward()
        opt.step()
        with t.no_grad():
            for a, b in zip(teacher.parameters(), enc.parameters()):
                a.lerp_(b, 0.05)
    with t.no_grad():
        h = enc(y[192:])
        truth = teacher(z[192:])
        pred = video(t.cat([enc(x[192:]), h], 1))
        base = (teacher(y[192:]) - truth).square().mean(1)
        errors = (pred - truth).square().mean(1)
        correction = truth - pred
        t.save(
            {
                "frames": t.stack([x, y, z], 1),
                "motion": delta,
                "prediction": pred,
                "error": correction,
            },
            out / "motion.pt",
        )
        return {
            "energy": float(errors.mean()),
            "persistence": float(base.mean()),
            "latent_sd": float(h.std(0).mean()),
            "conservation": float((x.sum(1) - z.sum(1)).abs().max()),
        }, (
            "Persistence error",
            "Predictive energy",
            base.numpy(),
            errors.numpy(),
            delta[192:, 0].numpy(),
        )
