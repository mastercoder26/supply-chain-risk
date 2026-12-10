"""Centrality baselines and ranking-quality metrics for node criticality."""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from .compiled import CompiledNetwork

BASELINE_NAMES: tuple[str, ...] = ("betweenness", "pagerank_rev", "pagerank_fwd", "degree", "throughput")


def centrality_scores(net: CompiledNetwork) -> dict[str, np.ndarray]:
    """Classical criticality heuristics for every node (index order of ``net``).

    * betweenness: directed shortest-path betweenness (unweighted);
    * pagerank_rev: PageRank on the *reversed* graph weighted by nominal lane flow,
      so importance flows from markets back to the suppliers that feed them;
    * pagerank_fwd: flow-weighted PageRank in the material-flow direction;
    * degree: in + out degree;
    * throughput: nominal weekly volume (a strong volume-based heuristic).
    """
    g = nx.DiGraph()
    g.add_nodes_from(range(net.n_nodes))
    for s, d, f in zip(net.src, net.dst, net.flow):
        g.add_edge(int(s), int(d), flow=float(f))
    btw = nx.betweenness_centrality(g)
    pr_rev = nx.pagerank(g.reverse(copy=True), weight="flow")
    pr_fwd = nx.pagerank(g, weight="flow")
    deg = dict(g.degree())
    order = range(net.n_nodes)
    return {
        "betweenness": np.array([btw[i] for i in order]),
        "pagerank_rev": np.array([pr_rev[i] for i in order]),
        "pagerank_fwd": np.array([pr_fwd[i] for i in order]),
        "degree": np.array([deg[i] for i in order], dtype=float),
        "throughput": np.asarray(net.q, dtype=float).copy(),
    }


def spearman(pred: np.ndarray, true: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties); 0 if a side is constant."""
    if np.ptp(pred) == 0 or np.ptp(true) == 0:
        return 0.0
    return float(spearmanr(pred, true).statistic)


def precision_at_k(pred: np.ndarray, true: np.ndarray, k: int) -> float:
    """Expected top-k precision under uniform random tie-breaking of ``pred``.

    Nodes strictly above the k-th predicted score are always selected; the remaining
    slots are filled uniformly from the tied group, so each tied node counts with
    probability ``slots / group size``.
    """
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    k = min(k, len(pred))
    true_top = np.zeros(len(true), dtype=bool)
    true_top[np.argsort(-true, kind="stable")[:k]] = True
    kth = np.sort(pred)[::-1][k - 1]
    above = pred > kth
    tied = pred == kth
    slots = k - int(above.sum())
    hits = float(true_top[above].sum()) + slots * float(true_top[tied].mean())
    return hits / k
