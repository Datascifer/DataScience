"""Create synthetic data and run the complete offline suite."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from .corpus import build, tokenize, write
from .embeddings import train
from .language import run
from .retrieval import Index, evaluate


def suite(seed=42, n=24, out="outputs/viii", ollama_model=None):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    docs, questions = build(seed, n)
    write(out / "catalog.csv", docs)
    write(out / "questions.csv", questions)
    index = Index(docs, out / "search.db")
    try:
        results = evaluate(index, questions, ollama_model)
    finally:
        index.db.close()
    write(out / "results.csv", results)
    known = [r for r in results if r["key"]]
    missing = [r for r in results if not r["key"]]

    def mean(rows, key):
        return float(np.mean([r[key] for r in rows]))

    scores = {
        "raw_mrr10": mean(known, "raw_rr"),
        "reranked_mrr10": mean(known, "rr"),
        "recall10": float(np.mean([r["raw_rr"] > 0 for r in known])),
        "answer_and_source": mean(known, "correct"),
        "abstention": mean(missing, "correct"),
        "rejected_outputs": sum(r["rejected"] for r in results),
    }
    # Drop explicit topic labels before fitting the classical baseline.
    texts = np.array([" ".join(tokenize(d["text"])[2:]) for d in docs])
    labels = np.array([d["topic"] for d in docs])
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
            texts, labels, [d["item"] for d in docs]
        )
    )
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression())
    scores["topic_accuracy"] = pipeline.fit(texts[a], labels[a]).score(
        texts[b], labels[b]
    )
    vectors = train(docs, seed)
    np.savez(out / "vectors.npz", **vectors)
    history, metrics = run(docs, out, seed)
    scores.update(metrics)
    scores.update(seed=seed, products=n, ollama_model=ollama_model)
    report = json.dumps(scores, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report, encoding="utf8")
    print(report)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, name in zip(axes[0], ["word2vec", "glove", "fasttext"]):
        xy = PCA(2).fit_transform(vectors[name])
        ax.scatter(*xy.T, s=12, alpha=0.6)
        for word, pt in zip(vectors["words"], xy):
            if word in ["delivery", "returns", "repair", "days"]:
                offset = {"delivery": 0.2, "returns": 0.4, "repair": 0.6, "days": 0.8}[
                    word
                ]
                ax.annotate(
                    word,
                    pt,
                    xytext=(1.02, offset),
                    textcoords="axes fraction",
                    fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6},
                )
        ax.margins(0.25)
        ax.set_title(name + " · PCA")
    for label, values in history.items():
        axes[1, 0].plot(values, label=label)
    axes[1, 0].legend()
    axes[1, 0].set(
        title="Training objectives",
        xlabel="Update index",
        ylabel="Loss (different tasks)",
    )
    axes[1, 1].bar(
        ["Vector", "Hybrid"], [scores["raw_mrr10"], scores["reranked_mrr10"]]
    )
    axes[1, 1].set(title="Answerable queries · MRR@10", ylim=(0, 1.05))
    axes[1, 2].bar(["A", "B", "C"], scores["expert_usage"])
    axes[1, 2].set(title="Token share by expert", ylim=(0, 1))
    fig.savefig(out / "diagnostics.png")
    plt.close(fig)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--out", default="outputs/viii")
    parser.add_argument("--ollama-model")
    suite(**vars(parser.parse_args()))
