"""Shock processes: Gaussian copula, Weibull outages, demand, GBM, CRN."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import multivariate_normal, norm

from supply_chain_risk.compiled import compile_network
from supply_chain_risk.shocks import (
    correlated_normals,
    gaussian_copula_events,
    gbm_prices,
    generate_shocks,
    latch_outages,
    weibull_durations,
)

CORR = np.array([[1.0, 0.6, 0.1], [0.6, 1.0, 0.3], [0.1, 0.3, 1.0]])


def test_latent_correlation_matches_target():
    z = correlated_normals(np.random.default_rng(0), CORR, (400_000,))
    np.testing.assert_allclose(np.corrcoef(z.T), CORR, atol=0.01)


def test_copula_marginals_and_joint_probability():
    p = np.array([0.1, 0.2, 0.05])
    ev = gaussian_copula_events(np.random.default_rng(1), CORR, p, (1_000_000,))
    np.testing.assert_allclose(ev.mean(axis=0), p, rtol=0.03)
    # joint exceedance equals the bivariate-normal orthant probability
    thr = norm.ppf(p[:2])
    expected = multivariate_normal(mean=[0, 0], cov=CORR[:2, :2]).cdf(thr)
    assert (ev[:, 0] & ev[:, 1]).mean() == pytest.approx(expected, rel=0.05)
    assert expected > p[0] * p[1]  # positive dependence raises co-occurrence


def test_independent_copula_gives_product_probability():
    p = np.array([0.2, 0.3])
    ev = gaussian_copula_events(np.random.default_rng(2), np.eye(2), p, (1_000_000,))
    assert (ev[:, 0] & ev[:, 1]).mean() == pytest.approx(0.06, rel=0.03)


def test_weibull_durations_positive_with_expected_mean():
    k, lam = 1.5, 4.0
    d = weibull_durations(np.random.default_rng(3), k, lam, (500_000,))
    assert d.min() >= 1
    # ceil adds on average ~0.5 week to the continuous mean lam*Gamma(1+1/k)
    assert d.mean() == pytest.approx(lam * gamma(1 + 1 / k) + 0.5, abs=0.08)


def test_latch_outages_overlapping_events():
    starts = np.zeros((1, 10), dtype=bool)
    durs = np.ones((1, 10), dtype=np.int32)
    starts[0, 1], durs[0, 1] = True, 3
    starts[0, 2], durs[0, 2] = True, 4
    down = latch_outages(starts, durs)
    assert down[0].tolist() == [False, True, True, True, True, True, False, False, False, False]


def test_gbm_moments():
    p = gbm_prices(np.random.default_rng(4), vol=0.2, drift=0.0, s=200_000, t=52)
    assert p[:, -1].mean() == pytest.approx(1.0, abs=0.005)
    assert np.log(p[:, -1]).std() == pytest.approx(0.2, rel=0.01)


def test_demand_mean_and_cv(net, cfg):
    sh = generate_shocks(net, cfg.shocks, 1.2, 4_000, cfg.horizon_weeks, seed=5)
    m = net.market_idx[0]
    d = sh.demand[:, m, :]
    assert d.mean() == pytest.approx(net.demand_mean[m], rel=0.01)
    assert d.std() / d.mean() == pytest.approx(cfg.shocks.demand_cv, rel=0.05)
    assert sh.demand[:, ~net.is_market].max() == 0.0
    assert not sh.node_down[:, net.is_market].any()


def test_common_random_numbers_survive_added_lane(graph, net, cfg):
    g2: nx.DiGraph = graph.copy()
    raw = [n for n, d in g2.nodes(data=True) if d["tier"] == 0]
    comp = [n for n, d in g2.nodes(data=True) if d["tier"] == 1]
    u, v = next((a, b) for a in raw for b in comp if not g2.has_edge(a, b))
    g2.add_edge(u, v, family=0, share=0.2, mode=0, premium=0.0)
    net2 = compile_network(g2, cfg.network.modes, cfg.costs, price=net.price)
    s1 = generate_shocks(net, cfg.shocks, 1.2, 50, cfg.horizon_weeks, seed=6)
    s2 = generate_shocks(net2, cfg.shocks, 1.2, 50, cfg.horizon_weeks, seed=6)
    np.testing.assert_array_equal(s1.node_down, s2.node_down)
    np.testing.assert_array_equal(s1.demand, s2.demand)
    keys2 = list(net2.edge_key)
    for e, key in enumerate(net.edge_key):
        np.testing.assert_array_equal(s1.lane_down[:, e], s2.lane_down[:, keys2.index(key)])
