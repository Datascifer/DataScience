import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from nlp.corpus import build, tokenize
from nlp.language import Experts, LoRA
from nlp.retrieval import Index, answer, evaluate, intent
from nlp.run import suite


class NLPTests(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(build(), build())
        self.assertNotEqual(build(), build(7))
        self.assertEqual(tokenize("Ｆix Café!"), ["fix", "café"])
        with self.assertRaises(ValueError):
            build(n=2)

    def test_identifier_fallback(self):
        docs, questions = build(17, 96)
        index = Index(docs)
        self.addCleanup(index.db.close)
        self.assertTrue(all(r["correct"] for r in evaluate(index, questions)))
        with patch.object(
            index.tfidf, "transform", return_value=index.tfidf.transform(["unseen"])
        ):
            raw, ranked = index.search("fix nova001")
            self.assertFalse(raw)
            self.assertEqual(ranked[0]["key"], "nova001-repair")

    def test_search(self):
        d, q = build()
        index = Index(d)
        self.addCleanup(index.db.close)
        rows = evaluate(index, q)
        self.assertEqual(len(rows), 84)
        self.assertTrue(all(r["correct"] for r in rows))
        self.assertGreater(sum(r["rr"] for r in rows), sum(r["raw_rr"] for r in rows))
        self.assertIsNone(intent("fix nova001 or nova002"))
        self.assertIsNone(intent("fix or return nova001"))
        self.assertEqual(answer("fix nova001", []), ("UNKNOWN", "", False))

    @patch("nlp.retrieval.urlopen")
    def test_ollama_contract(self, request):
        d = build()[0][0]
        query = d["topic"] + " " + d["item"]
        response = request.return_value.__enter__.return_value
        response.read.return_value = b'{"response":"999 days"}'
        self.assertEqual(answer(query, [d], "local"), ("UNKNOWN", "", True))
        payload = json.loads(request.call_args.args[0].data)
        self.assertFalse(payload["stream"])
        expected = answer(query, [d])
        response.read.return_value = json.dumps({"response": expected[0]}).encode()
        self.assertEqual(answer(query, [d], "local"), expected)

    def test_frozen_base(self):
        base = torch.nn.Linear(8, 4)
        x = torch.ones(4, 8)
        adapter = LoRA(base)
        torch.testing.assert_close(base(x), adapter(x))
        adapter(x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(adapter.up.weight.grad.abs().sum(), 0)

    def test_top_one(self):
        layer = Experts()
        x = torch.randn(15, 32)
        y, loss, usage = layer(x)
        self.assertEqual(x.shape, y.shape)
        self.assertAlmostEqual(usage.sum().item(), 1, places=5)
        (y.square().mean() + loss).backward()
        self.assertGreater(layer.gate.weight.grad.abs().sum(), 0)

    def test_offline_suite(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            metrics = suite(out=out)
            self.assertTrue(np.isfinite(metrics["perplexity"]))
            self.assertGreater((out / "diagnostics.png").stat().st_size, 1000)
            with np.load(out / "vectors.npz") as vectors:
                for key in ["word2vec", "fasttext", "glove"]:
                    self.assertEqual(vectors[key].shape, (len(vectors["words"]), 16))
                    self.assertTrue(np.isfinite(vectors[key]).all())
            model = GPT2LMHeadModel.from_pretrained(
                out / "gpt", local_files_only=True
            ).eval()
            x = torch.tensor([[2, 5, 6, 7]])
            altered = x.clone()
            altered[0, -1] = 8
            torch.testing.assert_close(
                model(x).logits[:, :3], model(altered).logits[:, :3]
            )
