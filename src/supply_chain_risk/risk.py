"""Tail-risk metrics on loss samples (loss = reference profit - scenario profit)."""

from __future__ import annotations

import numpy as np


def value_at_risk(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical VaR_alpha: the alpha-quantile of the loss distribution."""
    return float(np.quantile(np.asarray(losses, dtype=float), alpha))


def conditional_value_at_risk(losses: np.ndarray, alpha: float = 0.95) -> float:
    """CVaR_alpha (expected shortfall) via the Rockafellar-Uryasev representation.

    ``CVaR = VaR + E[(L - VaR)^+] / (1 - alpha)``, which equals the mean of the
    worst ``(1 - alpha)`` fraction of losses for continuous distributions.
    """
    losses = np.asarray(losses, dtype=float)
    var = value_at_risk(losses, alpha)
    return float(var + np.mean(np.maximum(losses - var, 0.0)) / (1.0 - alpha))


def risk_summary(profit: np.ndarray, reference_profit: float, alpha: float,
                 risk_aversion: float) -> dict[str, float]:
    """Summarise a profit sample.

    Losses are measured against a common ``reference_profit`` (baseline network in a
    disruption-free year), so mitigation costs show up as losses too. The
    risk-adjusted profit is the mean-CVaR criterion
    ``E[profit] - lambda * (CVaR_alpha(loss) - E[loss])``.
    """
    profit = np.asarray(profit, dtype=float)
    losses = reference_profit - profit
    var, cvar = value_at_risk(losses, alpha), conditional_value_at_risk(losses, alpha)
    exp_loss = float(losses.mean())
    return {
        "expected_profit": float(profit.mean()),
        "profit_std": float(profit.std(ddof=1)),
        "profit_se": float(profit.std(ddof=1) / np.sqrt(len(profit))),
        "expected_loss": exp_loss,
        "var": var,
        "cvar": cvar,
        "profit_p5": float(np.quantile(profit, 1.0 - alpha)),
        "risk_adjusted_profit": float(profit.mean() - risk_aversion * (cvar - exp_loss)),
    }


def disruption_summary(profit: np.ndarray, profit_no_disruption: np.ndarray,
                       alpha: float) -> dict[str, float]:
    """Risk of the disruption-caused loss ``profit_no_disruption - profit`` (paired
    scenarios with identical demand and commodity paths)."""
    losses = np.asarray(profit_no_disruption, float) - np.asarray(profit, float)
    return {
        "expected_loss": float(losses.mean()),
        "loss_se": float(losses.std(ddof=1) / np.sqrt(len(losses))),
        "var": value_at_risk(losses, alpha),
        "cvar": conditional_value_at_risk(losses, alpha),
    }
