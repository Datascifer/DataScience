import networkx as nx
import numpy as np
import torch as t
from torch import nn

from deep_learning.models import Graph

from .xi_science import fit


def run(seed, out):
    t.manual_seed(seed)
    g = nx.stochastic_block_model([40, 40], [[0.32, 0.03], [0.03, 0.32]], seed=seed)
    a = t.tensor(nx.to_numpy_array(g), dtype=t.bool)
    y = t.arange(80) // 40
    x = t.randn(80, 8) + 0.5 * y[:, None]
    train = t.arange(80) % 4 != 0
    metrics = {}
    for kind in ["gcn", "gat", "sage"]:
        net = Graph(kind)
        fit(
            net,
            lambda net=net: nn.functional.cross_entropy(net(x, a)[train], y[train]),
            40,
        )
        metrics[kind] = float((net(x, a)[~train].argmax(1) == y[~train]).float().mean())
    # Typed graph facts are exported apart from the GNN inputs.
    kg = nx.MultiDiGraph()
    for u, v in g.edges:
        kg.add_edge(str(u), str(v), relation="linked")
    for i in g:
        kg.add_edge(str(i), "block" + str(i // 40), relation="member")
    nx.write_graphml(kg, out / "knowledge.graphml")
    return metrics, (
        "Degree",
        "Betweenness",
        np.array([g.degree(i) for i in g]),
        np.array(list(nx.betweenness_centrality(g).values())),
        y.numpy(),
    )
