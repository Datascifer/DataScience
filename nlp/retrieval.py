"""Persistent local vector search, lexical reranking and evidence checks."""

import json
import re
import sqlite3
from urllib.request import Request, urlopen

import sqlite_vec
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import TOPICS, tokenize


def intent(query):
    words = set(tokenize(query))
    topics = [
        k
        for k, (terms, verb) in TOPICS.items()
        if words.intersection([k, verb, *terms.split()])
    ]
    items = [w for w in words if re.fullmatch(r"[a-z]+[0-9]+", w)]
    if len(topics) != 1 or len(items) != 1:
        return None
    return items[0], topics[0]


class Index:
    def __init__(self, docs, path=":memory:"):
        self.docs = docs
        self.by_item = {}
        for d in docs:
            self.by_item.setdefault(d["item"], []).append(d)
        self.tfidf = TfidfVectorizer(analyzer=tokenize)
        matrix = self.tfidf.fit_transform([d["text"] for d in docs])
        self.svd = TruncatedSVD(
            n_components=min(32, min(matrix.shape) - 1), random_state=42
        )
        vectors = normalize(self.svd.fit_transform(matrix))
        self.db = sqlite3.connect(path)
        self.db.enable_load_extension(True)
        try:
            sqlite_vec.load(self.db)
        finally:
            self.db.enable_load_extension(False)
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS catalog_vectors(id INTEGER PRIMARY KEY, doc_key TEXT UNIQUE, embedding BLOB)"
            )
            self.db.execute("DELETE FROM catalog_vectors")
            self.db.executemany(
                "INSERT INTO catalog_vectors VALUES(?,?,?)",
                [
                    (i, d["key"], sqlite_vec.serialize_float32(v.tolist()))
                    for i, (d, v) in enumerate(zip(docs, vectors))
                ],
            )

    def search(self, query, k=10):
        if k < 1:
            raise ValueError("Positive candidate count required")
        request = intent(query)
        if not request:
            return [], []
        item, topic = request
        vector = normalize(self.svd.transform(self.tfidf.transform([query])))
        if not vector.any():
            return [], sorted(
                self.by_item.get(item, []), key=lambda d: d["topic"] != topic
            )[:k]
        rows = self.db.execute(
            "SELECT id,vec_distance_cosine(embedding,?) AS distance FROM catalog_vectors ORDER BY distance,doc_key LIMIT ?",
            (sqlite_vec.serialize_float32(vector[0].tolist()), k),
        )
        raw = [self.docs[i] for i, _ in rows]
        candidates = raw + [d for d in self.by_item.get(item, []) if d not in raw]
        ranked = sorted(
            candidates, key=lambda d: (d["item"] != item, d["topic"] != topic)
        )
        return raw, ranked[:k]


def ollama(prompt, model):
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
    ).encode()
    req = Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=60) as r:
        return json.load(r)["response"].strip()


def answer(query, ranked, model=None):
    if not ranked or intent(query) != (ranked[0]["item"], ranked[0]["topic"]):
        return "UNKNOWN", "", False
    d = ranked[0]
    value = re.search(r"\b\d+ days\b", d["text"])
    if not value:
        return "UNKNOWN", "", False
    if model:
        result = ollama(
            f"Evidence: {d['text']}\nQuestion: {query}\nReturn only the duration as N days.",
            model,
        )
        if result != value.group():
            return "UNKNOWN", "", True
    return value.group(), d["key"], False


def evaluate(index, questions, model=None):
    rows = []
    for q in questions:
        raw, ranked = index.search(q["query"])
        prediction, citation, rejected = answer(q["query"], ranked, model)

        def rr(items, key=q["key"]):
            return next((1 / i for i, d in enumerate(items, 1) if d["key"] == key), 0.0)

        rows.append(
            {
                **q,
                "raw_rr": rr(raw),
                "rr": rr(ranked),
                "prediction": prediction,
                "citation": citation,
                "rejected": int(rejected),
                "correct": int((prediction, citation) == (q["answer"], q["key"])),
            }
        )
    return rows
