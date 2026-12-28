"""Offline Hugging Face language models, adapter training and sparse routing."""

import functools
import math
import operator

import torch as t
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertForMaskedLM, GPT2Config, GPT2LMHeadModel

from .corpus import tokenize


class LoRA(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 8 / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class Experts(nn.Module):
    def __init__(self, width=32, count=3):
        super().__init__()
        self.gate = nn.Linear(width, count)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
                for _ in range(count)
            ]
        )

    def forward(self, x):
        p = self.gate(x).softmax(-1)
        confidence, choice = p.max(-1)
        y = t.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = choice == i
            if mask.any():
                y[mask] = expert(x[mask]) * confidence[mask].unsqueeze(-1)
        usage = F.one_hot(choice, len(self.experts)).float().mean(0)
        return y, len(self.experts) * (usage * p.mean(0)).sum(), usage


def optimize(model, objective, steps):
    opt = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.005)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = objective()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    return losses


def run(docs, out, seed=42):
    t.manual_seed(seed)
    rows = [tokenize(d["text"]) for d in docs]
    # Group split prevents product overlap. Learn the vocabulary on training rows.
    products = sorted({s[0] for s in rows})
    held = set(products[::5])
    train = [s for s in rows if s[0] not in held]
    test = [s for s in rows if s[0] in held]
    words = ["[UNK]", "[MASK]", "[BOS]", "[EOS]"] + sorted(
        set(functools.reduce(operator.iadd, train, []))
    )
    ids = {w: i for i, w in enumerate(words)}

    def encode(batch):
        return t.tensor([[2] + [ids.get(w, 0) for w in s] + [3] for s in batch])

    x, z = encode(train), encode(test)
    size = len(words)
    bert = BertForMaskedLM(
        BertConfig(
            vocab_size=size,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=32,
            pad_token_id=None,
        )
    )
    masked = x.clone()
    masked[:, 2] = 1
    labels = t.full_like(x, -100)
    labels[:, 2] = x[:, 2]

    def objective():
        return bert(masked, labels=labels).loss

    history = {"bert": optimize(bert, objective, 40)}
    bert.requires_grad_(False)
    attn = bert.bert.encoder.layer[0].attention.self
    attn.value = LoRA(attn.value)
    history["lora"] = optimize(bert, objective, 40)
    assert attn.value.up.weight.count_nonzero()
    gpt = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=size,
            n_layer=1,
            n_head=4,
            n_embd=32,
            n_positions=32,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=3,
        )
    )
    history["gpt"] = optimize(
        gpt, lambda: gpt(x, attention_mask=t.ones_like(x), labels=x).loss, 15
    )
    gpt.eval()
    bert.eval()
    with t.no_grad():
        ppl = math.exp(gpt(z, attention_mask=t.ones_like(z), labels=z).loss.item())
        sample = gpt.generate(
            z[:1, :3],
            max_new_tokens=8,
            attention_mask=t.ones_like(z[:1, :3]),
            do_sample=False,
        )
        inputs = z.clone()
        inputs[:, 2] = 1
        acc = (bert(inputs).logits[:, 2].argmax(1) == z[:, 2]).float().mean().item()
        hidden = (
            gpt.transformer(x, attention_mask=t.ones_like(x))
            .last_hidden_state[:, 1:-1]
            .reshape(-1, 32)
        )
    experts = Experts()

    def route():
        rep, balance, _ = experts(hidden)
        logits = F.linear(rep, gpt.lm_head.weight.detach())
        return F.cross_entropy(logits, x[:, 2:].reshape(-1)) + 0.2 * balance

    history["moe"] = optimize(experts, route, 40)
    gpt.save_pretrained(out / "gpt")
    (out / "gpt" / "vocab.txt").write_text("\n".join(words), encoding="utf8")
    return history, {
        "perplexity": ppl,
        "masked_accuracy": acc,
        "generated": " ".join(words[i] for i in sample[0]),
        "expert_usage": experts(hidden)[2].tolist(),
    }
