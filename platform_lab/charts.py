"""ROC comparisons and paired scatter diagnostics using continuous scores."""

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.metrics import auc, roc_curve


def average_roc(paths):
    """Average piecewise linear ROCs while retaining both sides of vertical jumps."""
    grid = np.unique(np.concatenate([x for x, _ in paths]))
    values = []
    for x, y in paths:
        right = np.interp(grid, x, y)
        left = right.copy()
        unique, first = np.unique(x, return_index=True)
        left[np.searchsorted(grid, unique)] = y[first]
        values.append(np.column_stack((left, right)).ravel())
    return np.repeat(grid, 2), np.mean(values, axis=0), np.std(values, axis=0)


def curves(y, p, folds, binary_scores):
    y = np.asarray(y)
    p = np.asarray(p)
    if (
        p.ndim != 2
        or p.shape[1] < 2
        or y.ndim != 1
        or y.dtype.kind not in "iu"
        or not np.array_equal(np.unique(y), np.arange(p.shape[1]))
        or len(y) != len(p)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Need one score column for each observed class 0..K-1")
    labels = np.eye(p.shape[1])[y]

    results = {}
    rates = []
    for i in range(p.shape[1]):
        x, t, _ = roc_curve(labels[:, i], p[:, i])
        results[f"Class {i} vs rest"] = (x, t)
        rates.append((x, t))
    results["Micro"] = roc_curve(labels.ravel(), p.ravel())[:2]
    results["Macro"] = average_roc(rates)[:2]
    binary = roc_curve(y == 1, binary_scores)[:2]
    results["Binary (class 1)"] = binary
    band = []
    for truth, scores in folds:
        if len(np.unique(truth)) != 2:
            raise ValueError("Both classes required per fold")
        x, t, _ = roc_curve(truth, scores)
        band.append((x, t))
    if not band:
        raise ValueError("Missing folds")
    return results, *average_roc(band)


def report(out, y, p, folds, features, actual, pred, binary_scores):
    data, x, mean, sd = curves(y, p, folds, binary_scores)
    titles = [
        "Binary ROC",
        "One-vs-rest ROC",
        "Micro and macro ROC",
        "Training folds ± 1 SD",
        "Observed vs predicted",
        "Residuals vs fitted",
        "PCA projection",
        "Feature relationship",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    html = make_subplots(rows=2, cols=4, subplot_titles=titles)
    areas = {}
    z = PCA(2).fit_transform(features)
    for i, ax in enumerate(axes.flat):
        ax.set_title(titles[i])
        col = i % 4 + 1
        row = i // 4 + 1
        if i < 4:
            names = [
                ["Binary (class 1)"],
                [k for k in data if k.startswith("Class")],
                ["Micro", "Macro"],
                [],
            ][i]
            ax.plot([0, 1], [0, 1], "--", color="gray")
            html.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line={"dash": "dot", "color": "gray"},
                    showlegend=False,
                ),
                row,
                col,
            )
            if i == 3:
                lo, hi = np.maximum(0, mean - sd), np.minimum(1, mean + sd)
                ax.fill_between(x, lo, hi, alpha=0.2)
                html.add_trace(
                    go.Scatter(
                        x=np.r_[x, x[::-1]],
                        y=np.r_[lo, hi[::-1]],
                        fill="toself",
                        line={"width": 0},
                        name="Fold SD",
                    ),
                    row,
                    col,
                )
                names = ["CV mean"]
                data[names[0]] = (x, mean)
            for name in names:
                f, t = data[name]
                areas[name] = float(auc(f, t))
                label = f"{name} {areas[name]:.3f}"
                ax.plot(f, t, label=label)
                html.add_trace(go.Scatter(x=f, y=t, name=label, mode="lines"), row, col)
            ax.legend(fontsize=8, loc="lower right")
            a, b = "False positive rate", "True positive rate"
        else:
            u, v, a, b = [
                (actual, pred, "Observed", "Predicted"),
                (pred, actual - pred, "Fitted", "Residual"),
                (z[:, 0], z[:, 1], "PC1", "PC2"),
                (features[:, 0], features[:, 1], "Feature 0", "Feature 1"),
            ][i - 4]
            ax.scatter(u, v, c=y, s=14, alpha=0.75, cmap="viridis")
            html.add_trace(
                go.Scatter(
                    x=u,
                    y=v,
                    mode="markers",
                    marker={"color": y, "colorscale": "Viridis", "size": 6},
                    text=[f"Class {k}" for k in y],
                    showlegend=False,
                ),
                row,
                col,
            )
            if i in (4, 5):
                span = [min(u), max(u)]
                ref = span if i == 4 else [0, 0]
                ax.plot(span, ref, "k--")
                html.add_trace(
                    go.Scatter(
                        x=span,
                        y=ref,
                        mode="lines",
                        showlegend=False,
                        line={"dash": "dot", "color": "black"},
                    ),
                    row,
                    col,
                )
        ax.set(xlabel=a, ylabel=b)
        html.update_xaxes(title_text=a, row=row, col=col)
        html.update_yaxes(title_text=b, row=row, col=col)
    fig.supxlabel("Scatter colors by class     0 = purple     1 = teal     2 = yellow")
    fig.savefig(out / "diagnostics.png")
    plt.close(fig)
    html.update_layout(height=850, width=1550, legend_orientation="h")
    html.write_html(out / "diagnostics.html")
    return areas
