"""Frozen configuration dataclasses holding every model assumption.

All numeric defaults are *input assumptions* (not results). Their rationale and,
where applicable, literature sources are documented in README.md
("Input assumptions"). Keeping them in one module makes the assumptions auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TIER_NAMES: tuple[str, ...] = ("raw", "component", "tier1", "assembler", "dc", "market")
RAW, COMPONENT, TIER1, ASSEMBLER, DC, MARKET = range(6)
N_TIERS = len(TIER_NAMES)

REGION_NAMES: tuple[str, ...] = ("East Asia", "SE Asia", "Europe", "N. America")
MODE_NAMES: tuple[str, ...] = ("sea", "air", "rail", "truck")
SEA, AIR, RAIL, TRUCK = range(4)


@dataclass(frozen=True)
class ModeParams:
    """Per-transport-mode lane parameters (indexed by MODE_NAMES)."""

    lead_weeks: tuple[int, ...] = (5, 1, 3, 1)
    cost_per_unit: tuple[float, ...] = (0.6, 4.0, 1.2, 0.8)
    weekly_failure_prob: tuple[float, ...] = (0.004, 0.001, 0.003, 0.002)
    failure_weibull_scale: tuple[float, ...] = (2.0, 1.0, 1.5, 1.0)
    failure_weibull_shape: float = 1.2


@dataclass(frozen=True)
class NetworkConfig:
    """Parameters of the random multi-tier network generator."""

    tier_size_ranges: tuple[tuple[int, int], ...] = (
        (4, 9), (5, 10), (4, 9), (2, 4), (3, 6), (3, 7),
    )
    families_per_tier: tuple[tuple[int, int], ...] = (
        (0, 0), (1, 2), (1, 2), (2, 3), (1, 1), (1, 1),
    )
    p_single_source: float = 0.55
    dual_share_options: tuple[tuple[float, float], ...] = ((0.5, 0.5), (0.6, 0.4), (0.7, 0.3))
    slack_range: tuple[float, float] = (0.10, 0.40)
    out_cover_range: tuple[float, float] = (0.5, 2.0)
    in_cover_range: tuple[float, float] = (1.0, 3.0)
    node_hazard_ranges: tuple[tuple[float, float], ...] = (
        (0.001, 0.004), (0.001, 0.003), (0.001, 0.003),
        (0.0005, 0.002), (0.0005, 0.0015), (0.0, 0.0),
    )
    value_added_ranges: tuple[tuple[float, float], ...] = (
        (5.0, 8.0), (7.0, 10.0), (12.0, 16.0), (15.0, 20.0), (1.5, 2.5), (0.0, 0.0),
    )
    demand_mean_range: tuple[float, float] = (800.0, 2500.0)
    region_probs: tuple[tuple[float, ...], ...] = (
        (0.35, 0.30, 0.15, 0.20),
        (0.45, 0.30, 0.15, 0.10),
        (0.45, 0.25, 0.20, 0.10),
        (0.40, 0.20, 0.20, 0.20),
        (0.10, 0.10, 0.40, 0.40),
        (0.15, 0.05, 0.40, 0.40),
    )
    modes: ModeParams = field(default_factory=ModeParams)


@dataclass(frozen=True)
class ShockConfig:
    """Disruption, demand and commodity-price process parameters (weekly time step)."""

    outage_weibull_shape: float = 1.3
    outage_weibull_scale: float = 5.0
    region_weekly_event_prob: tuple[float, ...] = (0.004, 0.005, 0.002, 0.0025)
    region_corr: tuple[tuple[float, ...], ...] = (
        (1.0, 0.5, 0.1, 0.1),
        (0.5, 1.0, 0.1, 0.1),
        (0.1, 0.1, 1.0, 0.3),
        (0.1, 0.1, 0.3, 1.0),
    )
    region_weibull_shape: float = 1.5
    region_weibull_scale: float = 4.0
    region_node_hit_prob: float = 0.5
    demand_cv: float = 0.15
    demand_ar: float = 0.5
    demand_common_corr: float = 0.3
    commodity_annual_vol: float = 0.20
    commodity_annual_drift: float = 0.0


@dataclass(frozen=True)
class CostConfig:
    """Economic parameters for the profit function."""

    markup: float = 1.25
    holding_rate_annual: float = 0.25
    stockout_penalty_frac: float = 0.30
    expedite_frac: float = 0.25
    expedite_threshold: float = 1.25


@dataclass(frozen=True)
class StrategyConfig:
    """Mitigation strategy parameters (each has an explicit cost)."""

    k_critical: int = 5
    dual_backup_share: float = 0.3
    dual_unit_premium: float = 0.05
    dual_fixed_fee_frac: float = 0.01
    safety_extra_cover_weeks: float = 4.0
    diversify_va_premium: float = 0.12
    diversify_fixed_fee_frac: float = 0.01
    reserve_frac: float = 0.6
    reserve_lag_weeks: int = 2
    reserve_fee_frac: float = 0.08
    reserve_exercise_premium: float = 0.30


@dataclass(frozen=True)
class GNNConfig:
    """GraphSAGE surrogate hyper-parameters."""

    hidden: int = 64
    layers: int = 4
    dropout: float = 0.1
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 300
    batch_graphs: int = 16
    patience: int = 60
    top_k: int = 10


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment sizes; ``quick()`` and ``full()`` give the two run modes."""

    seed: int = 20260
    horizon_weeks: int = 52
    main_tier_sizes: tuple[int, ...] = (6, 8, 7, 3, 5, 6)
    n_scenarios: int = 20_000
    chunk_size: int = 2_500
    crit_scenarios: int = 1_000
    forced_start_week: int = 10
    forced_duration_weeks: int = 6
    n_train_graphs: int = 480
    n_val_graphs: int = 100
    n_test_graphs: int = 120
    label_scenarios: int = 160
    cascade_scenarios: int = 5_000
    cascade_start_week: int = 4
    cascade_duration_weeks: int = 8
    risk_aversion: float = 0.5
    alpha: float = 0.95
    network: NetworkConfig = field(default_factory=NetworkConfig)
    shocks: ShockConfig = field(default_factory=ShockConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)

    @staticmethod
    def full() -> ExperimentConfig:
        """Configuration used for the committed results."""
        return ExperimentConfig()

    @staticmethod
    def quick() -> ExperimentConfig:
        """Small configuration for smoke tests (finishes in well under 3 minutes)."""
        return ExperimentConfig(
            n_scenarios=1_000,
            chunk_size=500,
            crit_scenarios=48,
            n_train_graphs=16,
            n_val_graphs=4,
            n_test_graphs=6,
            label_scenarios=16,
            cascade_scenarios=200,
            gnn=GNNConfig(epochs=40, patience=40),
        )
