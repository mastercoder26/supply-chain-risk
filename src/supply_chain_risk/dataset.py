"""Simulated criticality dataset: random networks labelled by forced-outage Monte Carlo."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import networkx as nx
import numpy as np
from torch_geometric.data import Data

from .compiled import CompiledNetwork, compile_network
from .config import ExperimentConfig
from .features import to_pyg
from .montecarlo import forced_outage_impact
from .network import generate_network

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphSample:
    """One labelled network. ``criticality`` is the expected profit loss of a forced
    outage as % of nominal annual revenue (NaN for markets)."""

    graph: nx.DiGraph
    net: CompiledNetwork
    criticality: np.ndarray
    criticality_se: np.ndarray
    data: Data
    label_seconds: float


def annual_revenue(net: CompiledNetwork, horizon: int) -> float:
    """Nominal revenue over the horizon at mean demand."""
    return float(net.price * net.demand_mean.sum() * horizon)


def label_network(g: nx.DiGraph, cfg: ExperimentConfig, n_scenarios: int, seed: int) -> GraphSample:
    """Compile ``g`` and label every supply node by forced-outage MC."""
    t0 = time.perf_counter()
    net = compile_network(g, cfg.network.modes, cfg.costs)
    supply = np.flatnonzero(~net.is_market)
    impact, se = forced_outage_impact(net, cfg, supply.tolist(), n_scenarios, seed)
    scale = 100.0 / annual_revenue(net, cfg.horizon_weeks)
    crit = np.full(net.n_nodes, np.nan)
    crit_se = np.full(net.n_nodes, np.nan)
    crit[supply], crit_se[supply] = impact * scale, se * scale
    data = to_pyg(net, cfg.shocks, np.nan_to_num(crit))
    return GraphSample(g, net, crit, crit_se, data, time.perf_counter() - t0)


def make_dataset(cfg: ExperimentConfig, n_graphs: int, split_seed: int) -> list[GraphSample]:
    """Generate and label ``n_graphs`` random networks (seed stream ``split_seed``)."""
    out = []
    for i in range(n_graphs):
        rng = np.random.default_rng([cfg.seed, split_seed, i])
        g = generate_network(rng, cfg.network)
        out.append(label_network(g, cfg, cfg.label_scenarios, seed=cfg.seed + 7919 * split_seed + i))
        if (i + 1) % 25 == 0:
            log.info("labelled %d/%d graphs (split %d)", i + 1, n_graphs, split_seed)
    return out
