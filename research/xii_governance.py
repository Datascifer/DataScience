import json

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split


def run(seed, out):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(800, 4))
    group = rng.integers(0, 2, len(x))
    y = (x[:, 0] + 0.4 * x[:, 1] + rng.normal(size=len(x)) > 0.6 * group).astype(int)
    a, b = train_test_split(
        np.arange(len(x)), stratify=group * 2 + y, random_state=seed
    )
    m = LogisticRegression().fit(x[a], y[a])
    p = m.predict_proba(x[b])[:, 1]
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    html = go.Figure()
    rates = []
    for g in (0, 1):
        mask = group[b] == g
        tn, fp, fn, tp = confusion_matrix(
            y[b][mask], p[mask] >= 0.5, labels=[0, 1]
        ).ravel()
        rates.append([tp / (tp + fn), fp / (fp + tn), float(np.mean(p[mask] >= 0.5))])
        f, t, _ = roc_curve(y[b][mask], p[mask])
        label = f"Group {chr(65 + g)} (n={mask.sum()})"
        for ax in axes:
            ax.plot(f, t, label=label)
            ax.scatter(fp / (fp + tn), tp / (tp + fn), s=45, marker="x")
        html.add_trace(go.Scatter(x=f, y=t, name=label, mode="lines"))
    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(
            xlabel="False positive rate", ylabel="True positive rate", ylim=(0, 1.02)
        )
        ax.legend(loc="lower right")
    axes[0].set_title("Group ROC · × marks threshold 0.5")
    axes[1].set(xlim=(0, 0.1), title="Low false positive region")
    fig.savefig(out / "group_roc.png")
    plt.close(fig)
    html.update_layout(
        title="Group ROC",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )
    html.write_html(out / "group_roc.html")
    importance = permutation_importance(
        m, x[b], y[b], random_state=seed
    ).importances_mean
    # A single sensitivity-one count release. Seeded for instruction only.
    noisy_count = float(y[b].sum() + rng.laplace(scale=1.0))
    card = {
        "use": "Synthetic audit only",
        "threshold": 0.5,
        "groups": ["A", "B"],
        "rates_tpr_fpr_selection": rates,
        "permutation_accuracy_drop": importance.tolist(),
        "limitation": "Synthetic groups. Seeded noise and raw evaluation rows offer no privacy guarantee.",
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    gaps = abs(np.diff(rates, axis=0)[0])
    np.savez(out / "audit.npz", y=y[b], scores=p, groups=group[b])
    return {
        "auc": roc_auc_score(y[b], p),
        "standardized_partial_auc": roc_auc_score(y[b], p, max_fpr=0.1),
        "tpr_gap": gaps[0],
        "fpr_gap": gaps[1],
        "selection_gap": gaps[2],
        "noisy_count": noisy_count,
    }, ("Signal", "Predicted probability", x[b, 0], p, group[b])
