"""Small corpus word vectors with shared vocabulary ordering."""

import functools
import operator

import numpy as np
import torch
from gensim.models import FastText, Word2Vec

from .corpus import tokenize


def glove(sentences, words, dim, epochs):
    ids = {w: i for i, w in enumerate(words)}
    counts = torch.zeros(len(words), len(words))
    for sentence in sentences:
        for i, w in enumerate(sentence):
            for j in range(max(0, i - 3), min(len(sentence), i + 4)):
                if i != j:
                    counts[ids[w], ids[sentence[j]]] += 1 / abs(i - j)
    a, b = counts.nonzero(as_tuple=True)
    freq = counts[a, b]
    weight = (freq / 10).clamp(max=1).pow(0.75)
    left, right = [torch.nn.Embedding(len(words), dim + 1) for _ in range(2)]
    opt = torch.optim.Adam([left.weight, right.weight], lr=0.04)
    for _ in range(epochs):
        u, v = left(a), right(b)
        score = (u[:, :-1] * v[:, :-1]).sum(1) + u[:, -1] + v[:, -1]
        loss = (weight * (score - freq.log()).square()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (left.weight + right.weight).detach().numpy()[:, :-1]


def train(docs, seed=42):
    torch.manual_seed(seed)
    sentences = [tokenize(d["text"]) for d in docs]
    words = sorted(set(functools.reduce(operator.iadd, sentences, [])))
    result = {"words": np.array(words), "glove": glove(sentences, words, 16, 60)}
    for name, cls, extra in [
        ("word2vec", Word2Vec, {}),
        ("fasttext", FastText, {"bucket": 4096}),
    ]:
        model = cls(
            sentences=sentences,
            vector_size=16,
            sg=1,
            min_count=1,
            workers=1,
            seed=seed,
            epochs=25,
            sample=0,
            **extra,
        )
        result[name] = model.wv[words]
    return result
