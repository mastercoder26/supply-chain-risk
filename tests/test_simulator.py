"""Flow simulator: steady state, conservation, non-negativity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from supply_chain_risk.shocks import calm_shocks, generate_shocks
from supply_chain_risk.simulator import simulate


@pytest.fixture(scope="module")
def stressed(net, cfg):
    """Shocks with 20x the usual hazards so buffers are exhausted frequently."""
    stressed_net = replace(net, hazard=np.asarray(net.hazard) * 20,
                           lane_hazard=np.asarray(net.lane_hazard) * 20)
    sh = generate_shocks(stressed_net, cfg.shocks, 1.2, 64, cfg.horizon_weeks, seed=3)
    return simulate(net, sh, cfg.costs, track_balances=True), sh


def test_calm_run_is_steady_state(net, cfg):
    res = simulate(net, calm_shocks(net, 2, cfg.horizon_weeks), cfg.costs, track_balances=True)
    np.testing.assert_allclose(res.fill_rate, 1.0)
    np.testing.assert_allclose(res.balances["prod"] / cfg.horizon_weeks, np.tile(net.q, (2, 1)),
                               rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(res.balances["final_out"], res.balances["init_out"], atol=1e-6)
    np.testing.assert_allclose(res.components["inventory_change"], 0.0, atol=1e-3)
    assert res.components["expedite"].max() == 0.0
    assert res.components["stockout"].max() == 0.0


def test_flow_conservation_under_disruptions(stressed, net):
    res, _ = stressed
    b = res.balances
    shipped_from = b["ship"] @ np.eye(net.n_nodes)[net.src]
    # node finished-goods balance: final = initial + produced - shipped (non-markets)
    supply = ~net.is_market
    np.testing.assert_allclose(b["final_out"][:, supply],
                               (b["init_out"] + b["prod"] - shipped_from)[:, supply], atol=1e-6)
    # lane balance gives arrivals; slot balance: final = initial + arrivals - consumption
    arrivals = b["init_pipe"] + b["ship"] - b["final_pipe"]
    arr_slot = arrivals @ np.eye(net.n_slots)[net.slot]
    np.testing.assert_allclose(b["final_in"], b["init_in"] + arr_slot - b["prod"][:, net.slot_owner],
                               atol=1e-6)
    # market "production" is sales and never exceeds demand
    assert np.all(res.sales_total <= res.demand_total + 1e-6)


def test_inventory_never_negative(stressed):
    res, _ = stressed
    assert res.balances["min_out"].min() >= -1e-9
    assert res.balances["min_in"].min() >= -1e-9
    assert res.fill_rate.min() < 0.999  # the stress test really did cause shortages


def test_outage_reduces_profit_with_common_random_numbers(net, cfg):
    sh = generate_shocks(net, cfg.shocks, 1.2, 32, cfg.horizon_weeks, seed=9)
    base = simulate(net, sh, cfg.costs).profit
    dc = int(np.flatnonzero(net.tier == 4)[0])
    down = sh.node_down.copy()
    down[:, dc, 5:15] = True
    hit = simulate(net, replace(sh, node_down=down), cfg.costs).profit
    assert hit.mean() < base.mean()


def test_profit_components_add_up(stressed, net):
    res, _ = stressed
    c = res.components
    recon = (c["revenue"] - c["production"] - c["transport"] - c["expedite"] - c["stockout"]
             - c["holding"] - c["reserve_exercise"] + c["inventory_change"] - c["fixed_fee"])
    np.testing.assert_allclose(res.profit, recon)
