"""Mitigation strategies: structure changes and explicit cost accounting."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from supply_chain_risk.compiled import compile_network
from supply_chain_risk.montecarlo import calm_profit
from supply_chain_risk.strategies import (
    STRATEGY_NAMES,
    build_strategies,
    capacity_reserve,
    dual_sourcing,
    regional_diversification,
    safety_stock,
)


def _critical(graph, k=4):
    """Sole suppliers of assemblers/tier-1 (deterministic, exercises every strategy)."""
    return sorted(n for n, d in graph.nodes(data=True) if d["tier"] in (2, 3))[:k]


def _compile(strategy, net, cfg):
    return compile_network(strategy.graph, cfg.network.modes, cfg.costs, price=net.price)


def test_strategies_do_not_mutate_input(graph, net, cfg):
    before = nx.to_dict_of_dicts(graph)
    attrs = {n: dict(d) for n, d in graph.nodes(data=True)}
    build_strategies(graph, net, _critical(graph), cfg.strategy, cfg.shocks)
    assert nx.to_dict_of_dicts(graph) == before
    assert {n: dict(d) for n, d in graph.nodes(data=True)} == attrs


def test_strategy_names_order(graph, net, cfg):
    names = [s.name for s in build_strategies(graph, net, _critical(graph), cfg.strategy, cfg.shocks)]
    assert tuple(names) == STRATEGY_NAMES


def test_capacity_reserve_fee_is_only_calm_cost(graph, net, cfg):
    crit = _critical(graph)
    s = capacity_reserve(graph, net, crit, cfg.strategy)
    idx = {n: i for i, n in enumerate(net.node_names)}
    expected = sum(cfg.strategy.reserve_fee_frac * 52 * cfg.strategy.reserve_frac
                   * net.q[idx[c]] * net.va_cost[idx[c]] for c in crit)
    assert s.fixed_fee == pytest.approx(expected)
    # reserve is never exercised without outages: calm-year cost == fee exactly
    assert calm_profit(net, cfg) - calm_profit(_compile(s, net, cfg), cfg) == pytest.approx(expected, rel=1e-9)


def test_safety_stock_cost_is_extra_holding(graph, net, cfg):
    crit = _critical(graph)
    s = safety_stock(graph, crit, cfg.strategy)
    snet = _compile(s, net, cfg)
    extra_units = np.asarray(snet.slot_target) - np.asarray(net.slot_target)
    expected = cfg.costs.holding_rate_annual / 52 * cfg.horizon_weeks * float(extra_units @ net.slot_value)
    assert expected > 0
    assert calm_profit(net, cfg) - calm_profit(snet, cfg) == pytest.approx(expected, rel=1e-6)


def test_dual_sourcing_adds_backup_with_share_and_fee(graph, net, cfg):
    crit = _critical(graph)
    s = dual_sourcing(graph, net, crit, cfg.strategy)
    added = set(s.graph.edges) - set(graph.edges)
    assert len(added) == len(s.actions) > 0
    for u, v in added:
        d = s.graph.edges[u, v]
        assert d["share"] == pytest.approx(cfg.strategy.dual_backup_share)
        assert d["premium"] > 0
        fam = [e for _, _, e in s.graph.in_edges(v, data=True) if e["family"] == d["family"]]
        assert sum(e["share"] for e in fam) == pytest.approx(1.0)
    assert s.fixed_fee > 0
    snet = _compile(s, net, cfg)
    assert snet.fixed_fee == pytest.approx(s.fixed_fee)


def test_regional_diversification_moves_to_safest_region(graph, net, cfg):
    crit = _critical(graph)
    s = regional_diversification(graph, net, crit, cfg.strategy, cfg.shocks)
    safest = int(np.argmin(cfg.shocks.region_weekly_event_prob))
    for c in crit:
        assert s.graph.nodes[c]["region"] == safest
        if graph.nodes[c]["region"] != safest:
            assert s.graph.nodes[c]["va_cost"] == pytest.approx(
                graph.nodes[c]["va_cost"] * (1 + cfg.strategy.diversify_va_premium))
    assert s.fixed_fee >= 0
