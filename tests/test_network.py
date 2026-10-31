"""Network generator and compiled representation invariants."""

from __future__ import annotations

import networkx as nx
import numpy as np

from supply_chain_risk.config import MARKET, RAW
from supply_chain_risk.network import generate_network


def test_generated_graph_is_layered_dag(graph, cfg):
    assert nx.is_directed_acyclic_graph(graph)
    for u, v in graph.edges:
        assert graph.nodes[v]["tier"] == graph.nodes[u]["tier"] + 1
    assert graph.number_of_nodes() == sum(cfg.main_tier_sizes)


def test_every_supplier_has_a_customer_and_every_buyer_inputs(graph):
    for n, d in graph.nodes(data=True):
        if d["tier"] < MARKET:
            assert graph.out_degree(n) > 0
        if d["tier"] > RAW:
            assert graph.in_degree(n) > 0


def test_family_shares_sum_to_one(net):
    totals = np.bincount(net.slot, weights=net.share, minlength=net.n_slots)
    np.testing.assert_allclose(totals, 1.0)


def test_nominal_flow_balance(net):
    # supplier output equals the sum of its outbound nominal lane flows
    out_flow = np.bincount(net.src, weights=net.flow, minlength=net.n_nodes)
    supply = ~net.is_market
    np.testing.assert_allclose(out_flow[supply], net.q[supply])
    np.testing.assert_allclose(net.q[net.is_market], net.demand_mean[net.is_market])
    # each input family of a node receives exactly the node's throughput
    in_slot = np.bincount(net.slot, weights=net.flow, minlength=net.n_slots)
    np.testing.assert_allclose(in_slot, net.q[net.slot_owner])


def test_capacity_exceeds_nominal_flow(net):
    supply = ~net.is_market
    assert np.all(net.cap[supply] >= net.q[supply])


def test_generator_is_deterministic(cfg):
    g1 = generate_network(np.random.default_rng(5), cfg.network)
    g2 = generate_network(np.random.default_rng(5), cfg.network)
    assert nx.utils.graphs_equal(g1, g2)
