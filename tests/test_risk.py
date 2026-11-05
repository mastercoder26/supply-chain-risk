"""VaR/CVaR estimators against analytic results."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from supply_chain_risk.risk import (
    conditional_value_at_risk,
    disruption_summary,
    risk_summary,
    value_at_risk,
)


@pytest.mark.parametrize("alpha", [0.9, 0.95, 0.99])
def test_normal_var_cvar(alpha):
    mu, sigma = 2.0, 3.0
    x = np.random.default_rng(0).normal(mu, sigma, 2_000_000)
    z = norm.ppf(alpha)
    assert value_at_risk(x, alpha) == pytest.approx(mu + sigma * z, rel=5e-3)
    assert conditional_value_at_risk(x, alpha) == pytest.approx(
        mu + sigma * norm.pdf(z) / (1 - alpha), rel=5e-3)


def test_exponential_var_cvar():
    lam, alpha = 0.5, 0.95
    x = np.random.default_rng(1).exponential(1 / lam, 2_000_000)
    var = -np.log(1 - alpha) / lam
    assert value_at_risk(x, alpha) == pytest.approx(var, rel=5e-3)
    assert conditional_value_at_risk(x, alpha) == pytest.approx(var + 1 / lam, rel=5e-3)


def test_discrete_cvar_is_tail_mean():
    losses = np.arange(1, 101, dtype=float)
    assert conditional_value_at_risk(losses, 0.95) == pytest.approx(98.0)
    assert conditional_value_at_risk(losses, 0.95) >= value_at_risk(losses, 0.95)


def test_risk_summary_definitions():
    profit = np.random.default_rng(2).normal(10.0, 2.0, 50_000)
    s = risk_summary(profit, reference_profit=12.0, alpha=0.95, risk_aversion=0.5)
    assert s["expected_loss"] == pytest.approx(12.0 - profit.mean())
    assert s["risk_adjusted_profit"] == pytest.approx(
        profit.mean() - 0.5 * (s["cvar"] - s["expected_loss"]))
    assert s["cvar"] >= s["var"] >= s["expected_loss"]


def test_disruption_summary_is_paired():
    calm = np.array([10.0, 12.0, 8.0, 11.0])
    d = disruption_summary(calm - np.array([0.0, 1.0, 0.0, 3.0]), calm, 0.5)
    assert d["expected_loss"] == pytest.approx(1.0)
