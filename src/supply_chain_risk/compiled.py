"""Array ("compiled") representation of a supply network for the vectorised simulator.

``compile_network`` derives nominal flows, capacities, base-stock targets and
cumulative unit values from a NetworkX graph produced by :mod:`network` (or
modified by :mod:`strategies`). Arrays are made read-only so a compiled network is
effectively immutable.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from .config import MARKET, RAW, CostConfig, ModeParams


@dataclass(frozen=True)
class CompiledNetwork:
    """Immutable array view of a network. N nodes, E lanes, F input slots."""

    node_names: tuple[str, ...]
    node_key: np.ndarray
    tier: np.ndarray
    region: np.ndarray
    is_market: np.ndarray
    q: np.ndarray
    cap: np.ndarray
    va_cost: np.ndarray
    value: np.ndarray
    hazard: np.ndarray
    base_out: np.ndarray
    demand_mean: np.ndarray
    reserve_frac: np.ndarray
    reserve_unit_premium: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    slot: np.ndarray
    share: np.ndarray
    lead: np.ndarray
    mode: np.ndarray
    flow: np.ndarray
    unit_lane_cost: np.ndarray
    expedite_cost: np.ndarray
    lane_hazard: np.ndarray
    lane_scale: np.ndarray
    edge_key: np.ndarray
    slot_owner: np.ndarray
    slot_target: np.ndarray
    slot_value: np.ndarray
    price: float
    fixed_fee: float
    reserve_lag: int

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.node_names)

    @property
    def n_edges(self) -> int:
        """Number of lanes."""
        return int(self.src.shape[0])

    @property
    def n_slots(self) -> int:
        """Number of (node, input family) slots."""
        return int(self.slot_owner.shape[0])

    @property
    def market_idx(self) -> np.ndarray:
        """Indices of market nodes."""
        return np.flatnonzero(self.is_market)


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def _nominal_flows(g: nx.DiGraph, order: list[str]) -> dict[str, float]:
    q: dict[str, float] = {}
    for n in reversed(order):
        d = g.nodes[n]
        if d["tier"] == MARKET:
            q[n] = d["demand_mean"]
        else:
            q[n] = sum(e["share"] * q[v] for _, v, e in g.out_edges(n, data=True))
    return q


def _normalise_shares(g: nx.DiGraph) -> dict[tuple[str, str], float]:
    shares: dict[tuple[str, str], float] = {}
    for n in g.nodes:
        fam_tot: dict[int, float] = {}
        for _, _, e in g.in_edges(n, data=True):
            fam_tot[e["family"]] = fam_tot.get(e["family"], 0.0) + e["share"]
        for u, _, e in g.in_edges(n, data=True):
            shares[(u, n)] = e["share"] / fam_tot[e["family"]]
    return shares


def compile_network(g: nx.DiGraph, modes: ModeParams, cost: CostConfig,
                    price: float | None = None) -> CompiledNetwork:
    """Compile a network graph into arrays.

    Args:
        g: supply network DAG (see :func:`network.generate_network`).
        modes: transport mode parameters.
        cost: economic parameters (markup, expediting).
        price: fixed selling price; if None it is ``markup`` x demand-weighted landed
            unit cost (strategies pass the *baseline* price so it stays constant).
    """
    order = sorted(g.nodes, key=lambda n: g.nodes[n]["key"])
    idx = {n: i for i, n in enumerate(order)}
    shares = _normalise_shares(g)
    q_map = _nominal_flows(_with_shares(g, shares), order)
    nd = [g.nodes[n] for n in order]
    tier = np.array([d["tier"] for d in nd])
    q = np.array([q_map[n] for n in order])
    is_market = tier == MARKET

    edges = sorted(g.edges(data=True),
                   key=lambda e: (idx[e[1]], e[2]["family"], idx[e[0]]))
    slot_keys = sorted({(idx[v], e["family"]) for _, v, e in edges})
    slot_of = {k: s for s, k in enumerate(slot_keys)}
    src = np.array([idx[u] for u, _, _ in edges], dtype=np.int64)
    dst = np.array([idx[v] for _, v, _ in edges], dtype=np.int64)
    slot = np.array([slot_of[(idx[v], e["family"])] for _, v, e in edges], dtype=np.int64)
    share = np.array([shares[(u, v)] for u, v, _ in edges])
    mode = np.array([e["mode"] for _, _, e in edges], dtype=np.int64)
    lead = np.array(modes.lead_weeks)[mode]
    lane_cost = np.array(modes.cost_per_unit)[mode] + np.array([e["premium"] for *_, e in edges])
    flow = share * q[dst]

    va = np.array([d["va_cost"] for d in nd])
    slot_owner = np.array([k[0] for k in slot_keys], dtype=np.int64)
    value = np.zeros(len(order))
    slot_value = np.zeros(len(slot_keys))
    for t in range(RAW, MARKET + 1):  # forward pass: cumulative unit value by tier
        e_t = np.flatnonzero(tier[dst] == t)
        np.add.at(slot_value, slot[e_t], share[e_t] * (value[src[e_t]] + lane_cost[e_t]))
        in_val = np.zeros(len(order))
        np.add.at(in_val, slot_owner, slot_value)
        node_t = tier == t
        value[node_t] = va[node_t] + in_val[node_t]

    slot_lead = np.zeros(len(slot_keys))
    np.add.at(slot_lead, slot, share * lead)
    cover = np.array([nd[o]["family_cover"].get(f, nd[o]["in_cover"]) for o, f in slot_keys])
    slot_target = cover * q[slot_owner] + q[slot_owner] * slot_lead

    demand_mean = np.array([d["demand_mean"] for d in nd])
    if price is None:
        price = cost.markup * float(value[is_market] @ demand_mean[is_market]
                                    / demand_mean[is_market].sum())
    cap = np.where(is_market, np.inf, q * (1.0 + np.array([d["slack"] for d in nd])))
    return CompiledNetwork(
        node_names=tuple(order),
        node_key=_ro(np.array([d["key"] for d in nd], dtype=np.int64)),
        tier=_ro(tier), region=_ro(np.array([d["region"] for d in nd])),
        is_market=_ro(is_market), q=_ro(q), cap=_ro(cap), va_cost=_ro(va), value=_ro(value),
        hazard=_ro(np.array([d["hazard"] for d in nd])),
        base_out=_ro(np.where(is_market, 0.0, np.array([d["out_cover"] for d in nd]) * q)),
        demand_mean=_ro(demand_mean),
        reserve_frac=_ro(np.array([d["reserve_frac"] for d in nd])),
        reserve_unit_premium=_ro(np.array([d.get("reserve_premium", 0.0) for d in nd]) * va),
        src=_ro(src), dst=_ro(dst), slot=_ro(slot), share=_ro(share), lead=_ro(lead),
        mode=_ro(mode), flow=_ro(flow), unit_lane_cost=_ro(lane_cost),
        expedite_cost=_ro(cost.expedite_frac * value[src]),
        lane_hazard=_ro(np.array(modes.weekly_failure_prob)[mode]),
        lane_scale=_ro(np.array(modes.failure_weibull_scale)[mode]),
        edge_key=_ro(np.array([g.nodes[u]["key"] * 10_000 + g.nodes[v]["key"]
                               for u, v, _ in edges], dtype=np.int64)),
        slot_owner=_ro(slot_owner), slot_target=_ro(slot_target), slot_value=_ro(slot_value),
        price=float(price), fixed_fee=float(g.graph.get("fixed_fee", 0.0)),
        reserve_lag=int(g.graph.get("reserve_lag", 0)),
    )


def _with_shares(g: nx.DiGraph, shares: dict[tuple[str, str], float]) -> nx.DiGraph:
    h = g.copy()
    nx.set_edge_attributes(h, shares, "share")
    return h
