"""Monte Carlo drivers: strategy evaluation, forced-outage criticality and cascades."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .compiled import CompiledNetwork
from .config import ExperimentConfig
from .shocks import ScenarioShocks, calm_shocks, generate_shocks
from .simulator import simulate

_MAX_BATCH = 6_000


@dataclass(frozen=True)
class MCResult:
    """Concatenated Monte Carlo output for one network/strategy."""

    profit: np.ndarray
    profit_no_disruption: np.ndarray
    fill_rate: np.ndarray
    components_mean: dict[str, float]


def _shocks(net: CompiledNetwork, cfg: ExperimentConfig, n: int, seed: int, chunk: int) -> ScenarioShocks:
    return generate_shocks(net, cfg.shocks, cfg.network.modes.failure_weibull_shape, n,
                           cfg.horizon_weeks, seed, chunk)


def calm_profit(net: CompiledNetwork, cfg: ExperimentConfig) -> float:
    """Profit of ``net`` over one horizon with no disruptions and mean demand."""
    return float(simulate(net, calm_shocks(net, 1, cfg.horizon_weeks), cfg.costs).profit[0])


def without_disruptions(sh: ScenarioShocks) -> ScenarioShocks:
    """Same demand and commodity paths with every node and lane available."""
    return replace(sh, node_down=np.zeros_like(sh.node_down), lane_down=np.zeros_like(sh.lane_down))


def run_mc(net: CompiledNetwork, cfg: ExperimentConfig, n: int, seed: int) -> MCResult:
    """Evaluate ``net`` on ``n`` scenarios in chunks (chunk i uses stream ``(seed, i)``).

    Each scenario is also replayed without outages/lane failures (same demand and
    prices) so the disruption-caused loss can be isolated per scenario.
    """
    profits, calm, fills, comps = [], [], [], []
    for chunk, start in enumerate(range(0, n, cfg.chunk_size)):
        size = min(cfg.chunk_size, n - start)
        sh = _shocks(net, cfg, size, seed, chunk)
        res = simulate(net, sh, cfg.costs)
        calm.append(simulate(net, without_disruptions(sh), cfg.costs).profit)
        profits.append(res.profit)
        fills.append(res.fill_rate)
        comps.append(res.components)
    comp_mean = {k: float(np.concatenate([c[k] for c in comps]).mean()) for k in comps[0]}
    return MCResult(profit=np.concatenate(profits), profit_no_disruption=np.concatenate(calm),
                    fill_rate=np.concatenate(fills), components_mean=comp_mean)


def _tile(sh: ScenarioShocks, k: int) -> ScenarioShocks:
    return ScenarioShocks(node_down=np.tile(sh.node_down, (k, 1, 1)),
                          lane_down=np.tile(sh.lane_down, (k, 1, 1)),
                          demand=np.tile(sh.demand, (k, 1, 1)),
                          commodity=np.tile(sh.commodity, (k, 1)))


def _forced_losses(net: CompiledNetwork, cfg: ExperimentConfig, base: ScenarioShocks,
                   base_profit: np.ndarray, targets: list[int], on_lanes: bool,
                   start: int, duration: int) -> np.ndarray:
    """Profit loss matrix (len(targets), M) when each target is forced down."""
    m = base.n_scenarios
    per_batch = max(1, _MAX_BATCH // m)
    out = np.zeros((len(targets), m))
    weeks = slice(start, min(start + duration, cfg.horizon_weeks))
    for b0 in range(0, len(targets), per_batch):
        group = targets[b0:b0 + per_batch]
        sh = _tile(base, len(group))
        mask = sh.lane_down if on_lanes else sh.node_down
        for gi, tgt in enumerate(group):
            mask[gi * m:(gi + 1) * m, tgt, weeks] = True
        prof = simulate(net, sh, cfg.costs).profit.reshape(len(group), m)
        out[b0:b0 + len(group)] = base_profit[None, :] - prof
    return out


def forced_outage_impact(net: CompiledNetwork, cfg: ExperimentConfig, targets: list[int],
                         n: int, seed: int, on_lanes: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Expected profit loss (and its standard error) when each target node/lane fails.

    Uses common random numbers: every target sees the same ``n`` background
    scenarios, and the loss is measured against the same scenarios without the
    forced outage of ``cfg.forced_duration_weeks`` weeks from ``cfg.forced_start_week``.
    """
    base = _shocks(net, cfg, n, seed, 0)
    base_profit = simulate(net, base, cfg.costs).profit
    losses = _forced_losses(net, cfg, base, base_profit, targets, on_lanes,
                            cfg.forced_start_week, cfg.forced_duration_weeks)
    return losses.mean(axis=1), losses.std(axis=1, ddof=1) / np.sqrt(n)


def cascade_fill(net: CompiledNetwork, cfg: ExperimentConfig, node: int, n: int,
                 seed: int) -> np.ndarray:
    """Mean weekly demand-fulfilment (%) when ``node`` suffers a major outage."""
    base = _shocks(net, cfg, n, seed, 0)
    weeks = slice(cfg.cascade_start_week, cfg.cascade_start_week + cfg.cascade_duration_weeks)
    node_down = base.node_down.copy()
    node_down[:, node, weeks] = True
    res = simulate(net, replace(base, node_down=node_down), cfg.costs)
    return 100.0 * res.weekly_fill.mean(axis=0)
