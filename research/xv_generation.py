"""Two-dimensional flow matching, denoising diffusion and paired image/text retrieval."""

import torch as t
from torch import nn
from torch.nn import functional as F

from .xi_science import fit


def run(seed, out):
    t.manual_seed(seed)
    noise = t.randn(512, 2)
    data = 0.25 * t.randn_like(noise) + t.tensor([2.0, 1.0]) * t.sign(t.randn(512, 1))

    def network():
        return nn.Sequential(nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 2))

    flow = network()

    def velocity():
        u = t.rand(512, 1)
        return F.mse_loss(flow(t.cat([(1 - u) * noise + u * data, u], 1)), data - noise)

    fit(flow, velocity, 200)
    diffusion = network()
    beta = t.linspace(0.001, 0.16, 60)
    abar = (1 - beta).cumprod(0)

    def objective():
        i = t.randint(60, (512, 1))
        eps = t.randn_like(noise)
        noisy = abar[i].sqrt() * data + (1 - abar[i]).sqrt() * eps
        return F.mse_loss(diffusion(t.cat([noisy, i / 59], 1)), eps)

    fit(diffusion, objective, 250)
    with t.no_grad():
        z = t.randn_like(data)
        sample = t.randn_like(data)
        for i in range(20):
            z += flow(t.cat([z, t.full((512, 1), i / 20)], 1)) / 20
        for i in reversed(range(60)):
            eps = diffusion(t.cat([sample, t.full((512, 1), i / 59)], 1))
            sample = (sample - beta[i] * eps / (1 - abar[i]).sqrt()) / (
                1 - beta[i]
            ).sqrt()
            if i:
                sample += (
                    t.randn_like(sample)
                    * (beta[i] * (1 - abar[i - 1]) / (1 - abar[i])).sqrt()
                )
    # Token IDs encode the words horizontal and vertical.
    labels = t.arange(128) % 2
    images = t.zeros(128, 8, 8)
    images[::2, 3:5, :] = 1
    images[1::2, :, 3:5] = 1
    images += 0.2 * t.randn_like(images)
    image = nn.Linear(64, 8)
    text = nn.Embedding(2, 8)

    def logits():
        return F.normalize(image(images.flatten(1))) @ F.normalize(text.weight).T / 0.1

    fit(
        nn.ModuleList([image, text]),
        lambda: F.cross_entropy(logits()[:96], labels[:96]),
        40,
    )
    t.save(
        {
            "flow": z,
            "diffusion": sample,
            "reference": data,
            "images": images,
            "words": ["horizontal", "vertical"],
            "label": labels,
        },
        out / "paired.pt",
    )
    return {
        "retrieval": float((logits()[96:].argmax(1) == labels[96:]).float().mean()),
        "flow_distance": float(t.cdist(z, data).amin(1).mean()),
        "diffusion_distance": float(t.cdist(sample, data).amin(1).mean()),
    }, (
        "Generated x",
        "Generated y",
        z[:, 0].numpy(),
        z[:, 1].numpy(),
        z[:, 0].sign().numpy(),
    )
