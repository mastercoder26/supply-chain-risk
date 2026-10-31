"""Stochastic scenario generation: outages, lane failures, regional copula events,
demand and commodity prices.

Random streams are keyed by element id (node/lane key) so that the same node or
lane sees the *same* shocks across strategies (common random numbers), even when a
strategy adds lanes or relocates nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .compiled import CompiledNetwork
from .config import ShockConfig

_NODE, _LANE, _REGION, _REGION_HIT, _DEMAND_COMMON, _DEMAND_IDIO, _COMMODITY = range(1, 8)


@dataclass(frozen=True)
class ScenarioShocks:
    """Pre-sampled shocks for S scenarios over T weeks.

    Attributes:
        node_down: (S, N, T) bool, node unable to produce or ship.
        lane_down: (S, E, T) bool, lane unable to accept new shipments.
        demand: (S, N, T) float weekly demand (zero for non-market nodes).
        commodity: (S, T) commodity price index multiplying raw-material cost.
    """

    node_down: np.ndarray
    lane_down: np.ndarray
    demand: np.ndarray
    commodity: np.ndarray

    @property
    def n_scenarios(self) -> int:
        """Number of scenarios S."""
        return int(self.node_down.shape[0])

    @property
    def horizon(self) -> int:
        """Number of weeks T."""
        return int(self.node_down.shape[2])


def correlated_normals(rng: np.random.Generator, corr: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    """Draw standard normals with correlation ``corr`` along a new trailing axis."""
    chol = np.linalg.cholesky(np.asarray(corr, dtype=float))
    z = rng.standard_normal(size + (chol.shape[0],))
    return z @ chol.T


def gaussian_copula_events(rng: np.random.Generator, corr: np.ndarray, probs: np.ndarray,
                           size: tuple[int, ...]) -> np.ndarray:
    """Bernoulli events with marginal ``probs`` coupled by a Gaussian copula.

    Event k occurs when latent ``Z_k < Phi^{-1}(p_k)``, so marginals are exact and the
    dependence is that of the bivariate normal with correlation ``corr``.
    """
    z = correlated_normals(rng, corr, size)
    return z < norm.ppf(np.asarray(probs, dtype=float))


def weibull_durations(rng: np.random.Generator, shape: float, scale: np.ndarray | float,
                      size: tuple[int, ...]) -> np.ndarray:
    """Integer durations (weeks, >= 1) from a Weibull(shape, scale) distribution."""
    return np.maximum(1, np.ceil(scale * rng.weibull(shape, size))).astype(np.int32)


def latch_outages(starts: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """Turn event starts (..., T) and durations into a down mask (..., T).

    An event starting in week t keeps the element down for weeks t..t+d-1;
    overlapping events extend the outage to the later end.
    """
    down = np.zeros(starts.shape, dtype=bool)
    remaining = np.zeros(starts.shape[:-1], dtype=np.int32)
    for t in range(starts.shape[-1]):
        remaining = np.maximum(remaining - 1, np.where(starts[..., t], durations[..., t], 0))
        down[..., t] = remaining > 0
    return down


def _rng(seed: int, chunk: int, kind: int, key: int = 0) -> np.random.Generator:
    return np.random.default_rng([seed, chunk, kind, key])


def _node_outages(net: CompiledNetwork, cfg: ShockConfig, s: int, t: int, seed: int,
                  chunk: int) -> np.ndarray:
    n = net.n_nodes
    starts = np.zeros((s, n, t), dtype=bool)
    durs = np.ones((s, n, t), dtype=np.int32)
    for j in range(n):
        if net.hazard[j] <= 0:
            continue
        rng = _rng(seed, chunk, _NODE, int(net.node_key[j]))
        starts[:, j] = rng.random((s, t)) < net.hazard[j]
        durs[:, j] = weibull_durations(rng, cfg.outage_weibull_shape, cfg.outage_weibull_scale, (s, t))
    return latch_outages(starts, durs)


def _regional_outages(net: CompiledNetwork, cfg: ShockConfig, s: int, t: int, seed: int,
                      chunk: int) -> np.ndarray:
    rng = _rng(seed, chunk, _REGION)
    probs = np.asarray(cfg.region_weekly_event_prob)
    ev = gaussian_copula_events(rng, np.asarray(cfg.region_corr), probs, (s, t))  # (S,T,R)
    dur = weibull_durations(rng, cfg.region_weibull_shape, cfg.region_weibull_scale, ev.shape)
    starts = np.zeros((s, net.n_nodes, t), dtype=bool)
    durs = np.ones((s, net.n_nodes, t), dtype=np.int32)
    for j in np.flatnonzero(~net.is_market):
        r = int(net.region[j])
        hit = _rng(seed, chunk, _REGION_HIT, int(net.node_key[j])).random((s, t)) < cfg.region_node_hit_prob
        starts[:, j] = ev[:, :, r] & hit
        durs[:, j] = dur[:, :, r]
    return latch_outages(starts, durs)


def _lane_failures(net: CompiledNetwork, cfg_shape: float, s: int, t: int, seed: int,
                   chunk: int) -> np.ndarray:
    starts = np.zeros((s, net.n_edges, t), dtype=bool)
    durs = np.ones((s, net.n_edges, t), dtype=np.int32)
    for e in range(net.n_edges):
        rng = _rng(seed, chunk, _LANE, int(net.edge_key[e]))
        starts[:, e] = rng.random((s, t)) < net.lane_hazard[e]
        durs[:, e] = weibull_durations(rng, cfg_shape, float(net.lane_scale[e]), (s, t))
    return latch_outages(starts, durs)


def _demand(net: CompiledNetwork, cfg: ShockConfig, s: int, t: int, seed: int, chunk: int) -> np.ndarray:
    sig = np.sqrt(np.log1p(cfg.demand_cv**2))
    common = _rng(seed, chunk, _DEMAND_COMMON).standard_normal((s, t))
    demand = np.zeros((s, net.n_nodes, t))
    rho, phi = cfg.demand_common_corr, cfg.demand_ar
    for j in net.market_idx:
        idio = _rng(seed, chunk, _DEMAND_IDIO, int(net.node_key[j])).standard_normal((s, t))
        eps = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idio
        x = np.empty((s, t))
        x[:, 0] = sig * eps[:, 0]
        for k in range(1, t):
            x[:, k] = phi * x[:, k - 1] + np.sqrt(1.0 - phi**2) * sig * eps[:, k]
        demand[:, j] = net.demand_mean[j] * np.exp(x - 0.5 * sig**2)
    return demand


def gbm_prices(rng: np.random.Generator, vol: float, drift: float, s: int, t: int) -> np.ndarray:
    """Weekly geometric Brownian motion index starting from 1 (one step before week 0)."""
    dt = 1.0 / 52.0
    inc = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal((s, t))
    return np.exp(np.cumsum(inc, axis=1))


def generate_shocks(net: CompiledNetwork, cfg: ShockConfig, mode_shape: float, n: int,
                    horizon: int, seed: int, chunk: int = 0) -> ScenarioShocks:
    """Sample ``n`` scenarios of all shock processes for ``net``."""
    node_down = _node_outages(net, cfg, n, horizon, seed, chunk)
    node_down |= _regional_outages(net, cfg, n, horizon, seed, chunk)
    return ScenarioShocks(
        node_down=node_down,
        lane_down=_lane_failures(net, mode_shape, n, horizon, seed, chunk),
        demand=_demand(net, cfg, n, horizon, seed, chunk),
        commodity=gbm_prices(_rng(seed, chunk, _COMMODITY), cfg.commodity_annual_vol,
                             cfg.commodity_annual_drift, n, horizon),
    )


def calm_shocks(net: CompiledNetwork, n: int, horizon: int) -> ScenarioShocks:
    """Deterministic disruption-free scenarios: mean demand, commodity index 1."""
    demand = np.repeat(net.demand_mean[None, :, None], horizon, axis=2)
    return ScenarioShocks(
        node_down=np.zeros((n, net.n_nodes, horizon), dtype=bool),
        lane_down=np.zeros((n, net.n_edges, horizon), dtype=bool),
        demand=np.repeat(demand, n, axis=0),
        commodity=np.ones((n, horizon)),
    )
