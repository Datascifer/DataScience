"""Synthetic catalogue and QA fixtures with explicit gold evidence."""

import csv
import random
import re
import unicodedata
from pathlib import Path

TOPICS = {
    "delivery": ("shipping transit courier", "arrive"),
    "returns": ("refund exchange window", "return"),
    "repair": ("service maintenance workshop", "fix"),
}


def tokenize(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def build(seed=42, n=24):
    if n < 8:
        raise ValueError("Need at least eight products")
    rng = random.Random(seed)
    docs, questions = [], []
    for i in range(n):
        item = f"nova{i:03}"
        for topic, (terms, verb) in TOPICS.items():
            value = f"{rng.randint(1, 30)} days"
            key = f"{item}-{topic}"
            docs.append(
                {
                    "key": key,
                    "item": item,
                    "topic": topic,
                    "text": f"{item} {topic} {terms} takes {value}.",
                }
            )
            questions.append(
                {"query": f"How long to {verb} {item}?", "key": key, "answer": value}
            )
    for i in range(n // 4):
        questions.append(
            {"query": f"How long to fix orion{i:03}?", "key": "", "answer": "UNKNOWN"}
        )
        questions.append(
            {"query": f"What does nova{i:03} cost?", "key": "", "answer": "UNKNOWN"}
        )
    rng.shuffle(docs)
    rng.shuffle(questions)
    return docs, questions


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
