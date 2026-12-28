"""Procedural symbols only. No photographs or pretrained weights."""

import numpy as np
import torch as t
from torch import nn
from torchvision import models
from torchvision.ops import box_iou, masks_to_boxes

from .xi_science import fit


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(8, 2, 1), nn.ReLU(), nn.Conv2d(2, 8, 1)
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        x = (
            x
            * (self.se(x) + self.se(nn.functional.adaptive_max_pool2d(x, 1))).sigmoid()
        )
        return (
            x
            * self.spatial(
                t.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
            ).sigmoid()
        )


def run(seed, out):
    t.manual_seed(seed)
    grid = t.arange(32)
    centers = t.randint(8, 24, (96, 2))
    dx = grid[None, None, :] - centers[:, 0, None, None]
    dy = grid[None, :, None] - centers[:, 1, None, None]
    y = t.arange(96) % 2
    mask = t.where(
        y[:, None, None].bool(), dx**2 + dy**2 <= 36, (dx.abs() < 6) & (dy.abs() < 6)
    )
    x = mask.float()[:, None] + 0.18 * t.randn(96, 1, 32, 32)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), Attention(), nn.Conv2d(8, 1, 1)
    )
    fit(
        net,
        lambda: nn.functional.binary_cross_entropy_with_logits(
            net(x[:72].flip(3)), mask[:72, None].flip(3).float()
        ),
        60,
    )
    pred = net(x[72:])[:, 0] > 0
    truth = mask[72:]
    iou = (pred & truth).sum((1, 2)) / (pred | truth).sum((1, 2))
    boxes = t.zeros(len(pred), 4)
    valid = pred.any((1, 2))
    if valid.any():
        boxes[valid] = masks_to_boxes(pred[valid])
    biou = box_iou(boxes, masks_to_boxes(truth)).diag()
    # Grad-CAM for a separate shape classifier on frozen feature maps.
    h = net[:-1](x).detach().requires_grad_()
    clf = nn.Linear(8, 2)
    pooled = h.mean((2, 3)).detach()
    fit(clf, lambda: nn.functional.cross_entropy(clf(pooled[:72]), y[:72]), 150)
    scores = clf(h.mean((2, 3)))
    grad = t.autograd.grad(scores[72].max(), h)[0][72]
    cam = (grad.mean((1, 2), keepdim=True) * h[72]).sum(0).relu().detach()
    np.savez(
        out / "shapes.npz",
        images=x.numpy(),
        truth=mask.numpy(),
        prediction=pred.numpy(),
        cam=cam.numpy(),
        boxes=boxes.numpy(),
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, layout="constrained", figsize=(10, 3))
    for ax, a, title in zip(
        axes,
        [x[72, 0], truth[0], pred[0], cam],
        ["Input", "Mask", "Prediction", "Grad-CAM"],
    ):
        ax.imshow(a.numpy())
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(out / "segmentation.png")
    plt.close(fig)
    embedding = nn.Sequential(nn.Flatten(), nn.Linear(1024, 32))

    def contrast():
        a, b = [
            nn.functional.normalize(embedding(x[:72] + 0.1 * t.randn_like(x[:72])))
            for _ in range(2)
        ]
        return nn.functional.cross_entropy(a @ b.T / 0.15, t.arange(72))

    contrast_loss = fit(embedding, contrast, 25)
    return {
        "contrast_loss": contrast_loss,
        **symbols(seed, out),
        "mask_iou": iou.mean().item(),
        "box_iou": biou.mean().item(),
        "shape_acc": (scores[72:].argmax(1) == y[72:]).float().mean().item(),
    }, ("Mask IoU", "Box IoU", iou.numpy(), biou.numpy(), y[72:].numpy())


def backbones():
    for name in ("resnet18", "efficientnet_b0", "convnext_tiny", "vit_b_16", "swin_t"):
        net = getattr(models, name)(weights=None, num_classes=2).eval()
        with t.no_grad():
            out = net(t.zeros(1, 3, 224, 224))
            assert out.shape == (1, 2) and t.isfinite(out).all()
        del net


def symbols(seed, out):
    """Curved-mouth glyph recognition with two simulated contrast levels."""
    t.manual_seed(seed)
    labels = t.arange(160) % 2
    contrast = t.arange(160) // 2 % 2
    axis = t.linspace(-1, 1, 24)
    x, y = axis[None, None, :], axis[None, :, None]
    eyes = ((x.abs() - 0.35) ** 2 + (y + 0.35) ** 2) < 0.018
    mouth = (
        (y - 0.35 - (labels[:, None, None] * 2 - 1) * (0.2 - 2 * x**2)).abs() < 0.07
    ) & (x.abs() < 0.48)
    pixels = (mouth | eyes).float() * (
        1 - 0.45 * contrast[:, None, None]
    ) + 0.16 * t.randn(160, 24, 24)
    net = nn.Sequential(nn.Flatten(), nn.Linear(576, 2))
    fit(net, lambda: nn.functional.cross_entropy(net(pixels[:120]), labels[:120]), 30)
    acc = (net(pixels[120:]).argmax(1) == labels[120:]).float()
    t.save({"pixels": pixels, "shape": labels, "contrast": contrast}, out / "glyphs.pt")
    return {f"contrast_{i}": float(acc[contrast[120:] == i].mean()) for i in range(2)}
