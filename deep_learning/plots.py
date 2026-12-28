import matplotlib.pyplot as plt
import torch as t
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from torch.nn import functional as F
from umap import UMAP

from .data import fixtures
from .lab import update
from .models import Vision
from .train import run


def plots():
    model, (x, y, tr, va, te), history, p = run(out="outputs/vii/plot_fit")
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), layout="constrained")
    ax = axes.ravel()
    ax[0].plot(history)
    ax[0].legend(["Train", "Validation"])
    ax[0].set(title="Cross entropy", xlabel="Epoch index")
    for i, chart in enumerate(
        [ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay], 1
    ):
        chart.from_predictions(
            y[te].numpy(), (p >= 0.5).astype(int) if i == 1 else p, ax=ax[i]
        )
    model.zero_grad()
    F.cross_entropy(model(x[tr]), y[tr]).backward()
    ax[4].hist(t.cat([v.grad.flatten() for v in model.parameters()]).numpy(), bins=30)
    ax[4].set_title("Training gradients")
    z = model[:-1](x[va]).detach().numpy()
    ax[5].hist(z.flatten(), bins=30)
    ax[5].set_title("Validation activations")
    for a, method in zip(
        ax[6:], [PCA(2), TSNE(random_state=42), UMAP(random_state=42, n_jobs=1)]
    ):
        a.scatter(*method.fit_transform(z).T, c=y[va], s=10)
        a.set_title(type(method).__name__)
    fig.savefig("outputs/vii/diagnostics.png")
    plt.close(fig)
    d = fixtures()
    image = d["images"]
    net = Vision("cnn_attention")
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(15):
        update(net, F.cross_entropy(net(image[1:]), d["classes"][1:]), opt)
    acts = []
    hook = net.features.register_forward_hook(lambda m, i, o: acts.append(o))
    logits = net(image[:1])
    hook.remove()
    grad = t.autograd.grad(logits.max(), acts[0])[0]
    cam = (acts[0] * grad.mean((2, 3), keepdim=True)).sum(1).relu()
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    for a, tensor, title in zip(
        ax,
        [image[0, 0], net.attention[0], cam[0]],
        ["Held-out input", "Attention (head mean)", "Grad-CAM (predicted class)"],
    ):
        a.imshow(tensor.detach().numpy())
        a.set_title(title)
    fig.savefig("outputs/vii/vision.png")
    plt.close(fig)


if __name__ == "__main__":
    plots()
