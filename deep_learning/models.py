"""Small architecture studies for default fixtures (batch first)."""

import torch as t
from torch import nn
from torch.nn import functional as F


def dense(i, o):
    return nn.Sequential(nn.Linear(i, 32), nn.SiLU(), nn.Linear(32, o))


class Block(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.body = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1)
        )
        if kind == "efficientnet":
            self.body = nn.Sequential(
                nn.Conv2d(16, 32, 1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1, groups=32),
                nn.SiLU(),
            )
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(32, 8, 1),
                nn.SiLU(),
                nn.Conv2d(8, 32, 1),
                nn.Sigmoid(),
            )
            self.project = nn.Conv2d(32, 16, 1)

    def forward(self, x):
        h = self.body(x)
        if self.kind == "efficientnet":
            h = self.project(h * self.gate(h))
        return F.relu(h if self.kind == "vgg" else x + h)


def encoder():
    return nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)


class Vision(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 4, 4) if kind == "vit" else nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Identity() if kind == "vit" else nn.MaxPool2d(4),
        )
        if kind in ("resnet", "efficientnet", "vgg"):
            self.features.extend([Block(kind), Block(kind)])
        self.pos = nn.Parameter(t.randn(1, 16, 16) * 0.02)
        if kind == "cnn_lstm":
            self.mix = nn.LSTM(16, 16, batch_first=True)
        if kind in ("vit", "cnn_transformer"):
            self.mix = encoder()
        if kind == "cnn_attention":
            self.mix = nn.MultiheadAttention(16, 2, batch_first=True)
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        h = self.features(x).flatten(2).transpose(1, 2) + self.pos
        if self.kind == "cnn_lstm":
            h = self.mix(h)[0]
        if self.kind == "cnn_attention":
            h, self.attention = self.mix(h, h, h)
        if self.kind in ("vit", "cnn_transformer"):
            h = self.mix(h)
        return self.head(h.mean(1))


class Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "tcn":
            self.net = nn.Sequential(
                nn.ConstantPad1d((2, 0), 0),
                nn.Conv1d(2, 16, 3),
                nn.ReLU(),
                nn.ConstantPad1d((4, 0), 0),
                nn.Conv1d(16, 16, 3, dilation=2),
            )
        else:
            self.net = getattr(nn, kind.upper())(2, 16, batch_first=True)
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        h = (
            self.net(x.transpose(1, 2)).transpose(1, 2)
            if self.kind == "tcn"
            else self.net(x)[0]
        )
        return self.head(h)


class Language(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(16, 16)
        self.pos = nn.Parameter(t.randn(1, 64, 16) * 0.02)
        if kind != "attention":
            self.enc = encoder()
        else:
            self.att = nn.MultiheadAttention(16, 2, batch_first=True)
        if kind == "seq2seq":
            self.dec = nn.TransformerDecoderLayer(16, 2, 32, batch_first=True)
        self.out = nn.Linear(16, 2 if kind in ("attention", "encoder") else 16)

    def forward(self, tokens, source=None):
        def embed(x):
            return self.embed(x) + self.pos[:, : x.size(1)]

        x = embed(tokens)
        mask = t.ones(x.size(1), x.size(1), device=x.device, dtype=t.bool).triu(1)
        if self.kind == "attention":
            return self.out(self.att(x, x, x)[0].mean(1))
        if self.kind == "encoder":
            return self.out(self.enc(x).mean(1))
        if self.kind == "decoder":
            return self.out(self.enc(x, src_mask=mask))
        return self.out(self.dec(x, self.enc(embed(source)), tgt_mask=mask))


class Graph(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.linear = nn.Linear(8, 16, bias=False)
        if kind == "gat":
            self.score = nn.Linear(16, 2, bias=False)
        self.out = nn.Linear(32 if kind == "sage" else 16, 2)

    def forward(self, x, edges):
        h = self.linear(x)
        a = edges.float() + t.eye(len(x), device=x.device)
        deg = a.sum(1, keepdim=True)
        if self.kind == "gat":
            l, r = self.score(h).chunk(2, 1)
            z = F.leaky_relu(l + r.T, 0.2).masked_fill(a == 0, -t.inf).softmax(1) @ h
        elif self.kind == "sage":
            z = t.cat([h, edges.float() @ h / (deg - 1).clamp_min(1)], 1)
        else:
            z = (a / (deg * deg.T).sqrt()) @ h
        return self.out(F.relu(z))
