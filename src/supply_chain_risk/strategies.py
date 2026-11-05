"""Mitigation strategies. Each returns a modified *copy* of the network graph plus an
explicit annual fixed fee; operating costs (premiums, holding) are charged by the
simulator. Strategies target the ``k`` most critical nodes (from forced-outage MC).
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from .compiled import CompiledNetwork
from .config import ShockConfig, StrategyConfig
from .network import choose_mode

STRATEGY_NAMES: tuple[str, ...] = (
    "baseline", "dual sourcing", "safety stock", "regional diversif.", "capacity reserve",
)


@dataclass(frozen=True)
class Strategy:
    """A mitigation strategy instance applied to a specific network."""

    name: str
    graph: nx.DiGraph
    fixed_fee: float
    actions: tuple[str, ...]


def _with_fee(g: nx.DiGraph, fee: float, **graph_attrs: float) -> nx.DiGraph:
    g.graph.update(fixed_fee=fee, **graph_attrs)
    return g


def _family_suppliers(g: nx.DiGraph, dst: str, fam: int) -> list[str]:
    return [u for u, _, d in g.in_edges(dst, data=True) if d["family"] == fam]


def dual_sourcing(g0: nx.DiGraph, net: CompiledNetwork, critical: list[str],
                  cfg: StrategyConfig) -> Strategy:
    """Qualify a backup supplier for every family where a critical node is the sole
    source. The backup is the cheapest same-tier node (by cumulative unit value),
    preferring a different region; it takes ``dual_backup_share`` of the volume."""
    g = g0.copy()
    idx = {n: i for i, n in enumerate(net.node_names)}
    fee, actions = 0.0, []
    for c in critical:
        tier, reg = g.nodes[c]["tier"], g.nodes[c]["region"]
        for _, dst, d in list(g.out_edges(c, data=True)):
            fam = d["family"]
            members = _family_suppliers(g, dst, fam)
            if members != [c]:
                continue
            cands = [n for n, a in g.nodes(data=True) if a["tier"] == tier and n not in members]
            if not cands:
                continue
            backup = min(cands, key=lambda n: (g.nodes[n]["region"] == reg,
                                               float(net.value[idx[n]]), n))
            d["share"] = 1.0 - cfg.dual_backup_share
            mode = choose_mode(np.random.default_rng(g.nodes[backup]["key"] * 7 + g.nodes[dst]["key"]),
                               g.nodes[backup]["region"], g.nodes[dst]["region"])
            g.add_edge(backup, dst, family=fam, share=cfg.dual_backup_share, mode=mode,
                       premium=cfg.dual_unit_premium * float(net.value[idx[backup]]))
            fee += cfg.dual_fixed_fee_frac * 52.0 * float(net.q[idx[dst]] * net.value[idx[c]])
            actions.append(f"{backup}->{dst} backs up {c}")
    return Strategy("dual sourcing", _with_fee(g, fee), fee, tuple(actions))


def safety_stock(g0: nx.DiGraph, critical: list[str], cfg: StrategyConfig) -> Strategy:
    """Add ``safety_extra_cover_weeks`` of input cover at every customer buffer of a
    critical node (cost = extra holding, charged by the simulator)."""
    g = g0.copy()
    slots = sorted({(dst, d["family"]) for c in critical for _, dst, d in g.out_edges(c, data=True)})
    for dst, fam in slots:
        g.nodes[dst]["family_cover"] = {
            **g.nodes[dst]["family_cover"],
            fam: g.nodes[dst]["in_cover"] + cfg.safety_extra_cover_weeks,
        }
    actions = tuple(f"{dst}/fam{fam} +{cfg.safety_extra_cover_weeks:g}w" for dst, fam in slots)
    return Strategy("safety stock", _with_fee(g, 0.0), 0.0, actions)


def regional_diversification(g0: nx.DiGraph, net: CompiledNetwork, critical: list[str],
                             cfg: StrategyConfig, shocks: ShockConfig) -> Strategy:
    """Relocate critical nodes in higher-risk regions to the lowest-risk region at a
    value-added premium plus a fixed requalification fee; lanes get new modes."""
    g = g0.copy()
    idx = {n: i for i, n in enumerate(net.node_names)}
    region_p = np.asarray(shocks.region_weekly_event_prob)
    safest = int(np.argmin(region_p))
    fee, actions = 0.0, []
    for c in critical:
        old = g.nodes[c]["region"]
        if region_p[old] <= region_p[safest]:
            continue
        g.nodes[c]["region"] = safest
        g.nodes[c]["va_cost"] *= 1.0 + cfg.diversify_va_premium
        for u, v, d in list(g.in_edges(c, data=True)) + list(g.out_edges(c, data=True)):
            rng = np.random.default_rng(g.nodes[u]["key"] * 7 + g.nodes[v]["key"])
            d["mode"] = choose_mode(rng, g.nodes[u]["region"], g.nodes[v]["region"])
        fee += cfg.diversify_fixed_fee_frac * 52.0 * float(net.q[idx[c]] * net.value[idx[c]])
        actions.append(f"{c}: region {old}->{safest}")
    return Strategy("regional diversif.", _with_fee(g, fee), fee, tuple(actions))


def capacity_reserve(g0: nx.DiGraph, net: CompiledNetwork, critical: list[str],
                     cfg: StrategyConfig) -> Strategy:
    """Reserve contract-manufacturer capacity (``reserve_frac`` x nominal output) for
    critical nodes, usable after ``reserve_lag_weeks`` of outage at an exercise premium."""
    g = g0.copy()
    idx = {n: i for i, n in enumerate(net.node_names)}
    fee, actions = 0.0, []
    for c in critical:
        g.nodes[c]["reserve_frac"] = cfg.reserve_frac
        g.nodes[c]["reserve_premium"] = cfg.reserve_exercise_premium
        i = idx[c]
        fee += cfg.reserve_fee_frac * 52.0 * cfg.reserve_frac * float(net.q[i] * net.va_cost[i])
        actions.append(f"{c}: reserve {cfg.reserve_frac:.0%}")
    g = _with_fee(g, fee, reserve_lag=cfg.reserve_lag_weeks)
    return Strategy("capacity reserve", g, fee, tuple(actions))


def build_strategies(g: nx.DiGraph, net: CompiledNetwork, critical: list[str],
                     cfg: StrategyConfig, shocks: ShockConfig) -> list[Strategy]:
    """All strategies in :data:`STRATEGY_NAMES` order (baseline first)."""
    base = Strategy("baseline", _with_fee(g.copy(), 0.0), 0.0, ())
    return [
        base,
        dual_sourcing(g, net, critical, cfg),
        safety_stock(g, critical, cfg),
        regional_diversification(g, net, critical, cfg, shocks),
        capacity_reserve(g, net, critical, cfg),
    ]
