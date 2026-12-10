"""Random multi-tier supply network generator (NetworkX DiGraph).

Tiers: raw-material suppliers -> component makers -> tier-1 module suppliers ->
assemblers -> distribution centres (DCs) -> markets. Every non-raw node needs one
unit of each of its *input families* per unit of output (Leontief bill of
materials); suppliers inside one family are substitutes with nominal allocation
shares. Edges are transport lanes with a mode (sea/air/rail/truck).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from .config import (
    AIR,
    MARKET,
    N_TIERS,
    RAIL,
    RAW,
    SEA,
    TIER_NAMES,
    TRUCK,
    NetworkConfig,
)

_TIER_PREFIX = ("R", "C", "T", "A", "D", "M")
_EA, _EU = 0, 2


def node_name(tier: int, idx: int) -> str:
    """Short human-readable node id, e.g. ``T3`` for the 4th tier-1 supplier."""
    return f"{_TIER_PREFIX[tier]}{idx + 1}"


def choose_mode(rng: np.random.Generator, r_src: int, r_dst: int) -> int:
    """Pick a transport mode from the region pair (same region -> mostly truck)."""
    if r_src == r_dst:
        return int(rng.choice([TRUCK, RAIL], p=[0.85, 0.15]))
    if {r_src, r_dst} == {_EA, _EU}:
        return int(rng.choice([SEA, RAIL, AIR], p=[0.60, 0.25, 0.15]))
    return int(rng.choice([SEA, AIR], p=[0.80, 0.20]))


def _add_nodes(g: nx.DiGraph, rng: np.random.Generator, sizes: tuple[int, ...],
               cfg: NetworkConfig) -> list[list[str]]:
    tiers: list[list[str]] = []
    for t in range(N_TIERS):
        names = []
        for i in range(sizes[t]):
            name = node_name(t, i)
            haz_lo, haz_hi = cfg.node_hazard_ranges[t]
            va_lo, va_hi = cfg.value_added_ranges[t]
            g.add_node(
                name,
                tier=t,
                tier_name=TIER_NAMES[t],
                key=t * 1000 + i,
                region=int(rng.choice(len(cfg.region_probs[t]), p=cfg.region_probs[t])),
                slack=float(rng.uniform(*cfg.slack_range)),
                hazard=float(rng.uniform(haz_lo, haz_hi)),
                va_cost=float(rng.uniform(va_lo, va_hi)),
                out_cover=float(rng.uniform(*cfg.out_cover_range)),
                in_cover=float(rng.uniform(*cfg.in_cover_range)) if t != MARKET
                else float(rng.uniform(1.0, 2.0)),
                demand_mean=float(rng.uniform(*cfg.demand_mean_range)) if t == MARKET else 0.0,
                reserve_frac=0.0,
                family_cover={},
            )
            names.append(name)
        tiers.append(names)
    return tiers


def _add_lane(g: nx.DiGraph, rng: np.random.Generator, src: str, dst: str,
              family: int, share: float) -> None:
    mode = choose_mode(rng, g.nodes[src]["region"], g.nodes[dst]["region"])
    g.add_edge(src, dst, family=family, share=share, mode=mode, premium=0.0)


def _wire_tier(g: nx.DiGraph, rng: np.random.Generator, ups: list[str],
               downs: list[str], tier: int, cfg: NetworkConfig) -> None:
    """Create input families for every node of ``tier`` from the tier above.

    All nodes of a tier share one bill-of-materials size (number of input families),
    since substitutable suppliers make the same part.
    """
    lo, hi = cfg.families_per_tier[tier]
    n_fam = min(int(rng.integers(lo, hi + 1)), len(ups))
    for dst in downs:
        pool = list(rng.permutation(ups))
        for fam in range(n_fam):
            single = rng.random() < cfg.p_single_source or len(pool) < 2
            if single:
                _add_lane(g, rng, pool.pop(), dst, fam, 1.0)
            else:
                shares = cfg.dual_share_options[int(rng.integers(len(cfg.dual_share_options)))]
                for s in shares:
                    _add_lane(g, rng, pool.pop(), dst, fam, float(s))
            if not pool:
                break
    # every upstream node must serve at least one customer: attach each orphan as a
    # 35% alternate to the least-diversified family of the least-supplied customer
    for src in ups:
        if g.out_degree(src) == 0:
            dst = min(downs, key=lambda n: (g.in_degree(n), rng.random()))
            members: dict[int, list[str]] = {}
            for u, _, d in g.in_edges(dst, data=True):
                members.setdefault(d["family"], []).append(u)
            fam = min(members, key=lambda f: (len(members[f]), f))
            for u in members[fam]:
                g.edges[u, dst]["share"] *= 0.65
            _add_lane(g, rng, src, dst, fam, 0.35)


def generate_network(rng: np.random.Generator, cfg: NetworkConfig,
                     tier_sizes: tuple[int, ...] | None = None) -> nx.DiGraph:
    """Generate one random supply network.

    Args:
        rng: NumPy generator (determines the full topology and attributes).
        cfg: generator parameters.
        tier_sizes: fixed nodes per tier; sampled from ``cfg.tier_size_ranges`` if None.

    Returns:
        A DAG whose nodes carry tier/region/capacity/cost/hazard attributes and whose
        edges carry family, allocation share and transport mode.
    """
    if tier_sizes is None:
        tier_sizes = tuple(int(rng.integers(lo, hi + 1)) for lo, hi in cfg.tier_size_ranges)
    g = nx.DiGraph()
    tiers = _add_nodes(g, rng, tier_sizes, cfg)
    for t in range(RAW + 1, N_TIERS):
        _wire_tier(g, rng, tiers[t - 1], tiers[t], t, cfg)
    return g


__all__ = ["choose_mode", "generate_network", "node_name"]
