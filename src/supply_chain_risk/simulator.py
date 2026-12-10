"""Discrete-time (weekly) multi-echelon flow simulator, vectorised over scenarios.

Each week, for every scenario simultaneously:
  1. in-transit shipments due this week arrive into input-family buffers;
  2. nodes produce ``min(effective capacity, base-stock target, scarcest input)``
     (Leontief: one unit of every input family per output unit); markets "produce"
     sales = min(demand, shelf stock), unmet demand is lost;
  3. every input slot orders up to its inventory-position target; orders are split
     among the family's *currently available* suppliers by allocation share
     (automatic re-routing when a supplier or lane is down);
  4. suppliers ship pro-rata from on-hand stock; shipments enter the lane pipeline.
Profit = revenue - production cost (raw cost x commodity index) - transport -
expediting - stockout penalty - holding - reserve-contract exercise premium
+ terminal inventory change - fixed mitigation fees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .compiled import CompiledNetwork
from .config import RAW, CostConfig
from .shocks import ScenarioShocks


@dataclass(frozen=True)
class SimResult:
    """Per-scenario outcome arrays (length S) plus weekly fill rates (S, T)."""

    profit: np.ndarray
    components: dict[str, np.ndarray]
    demand_total: np.ndarray
    sales_total: np.ndarray
    weekly_fill: np.ndarray
    balances: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def fill_rate(self) -> np.ndarray:
        """Annual demand fulfilment fraction per scenario."""
        return self.sales_total / np.maximum(self.demand_total, 1e-12)


@dataclass
class _State:
    out_inv: np.ndarray
    in_inv: np.ndarray
    pipe: np.ndarray
    ring: np.ndarray
    streak: np.ndarray


def _initial_state(net: CompiledNetwork, s: int) -> _State:
    lm = int(net.lead.max()) + 1
    ring = np.zeros((lm, s, net.n_edges))
    for e in range(net.n_edges):
        ring[: net.lead[e], :, e] = net.flow[e]
    slot_lead = np.zeros(net.n_slots)
    np.add.at(slot_lead, net.slot, net.share * net.lead)
    in0 = net.slot_target - net.q[net.slot_owner] * slot_lead
    return _State(
        out_inv=np.repeat(net.base_out[None, :], s, axis=0),
        in_inv=np.repeat(in0[None, :], s, axis=0),
        pipe=np.repeat((net.flow * net.lead)[None, :], s, axis=0),
        ring=ring,
        streak=np.zeros((s, net.n_nodes), dtype=np.int32),
    )


def _inventory_value(net: CompiledNetwork, st: _State) -> np.ndarray:
    lane_val = net.value[net.src] + net.unit_lane_cost
    return st.out_inv @ net.value + st.in_inv @ net.slot_value + st.pipe @ lane_val


class _Matrices:
    """Dense incidence matrices used for segment sums (E x N, E x F) and slot gathers."""

    def __init__(self, net: CompiledNetwork) -> None:
        self.a_src = np.zeros((net.n_edges, net.n_nodes))
        self.a_src[np.arange(net.n_edges), net.src] = 1.0
        self.a_slot = np.zeros((net.n_edges, net.n_slots))
        self.a_slot[np.arange(net.n_edges), net.slot] = 1.0
        n_fam = np.bincount(net.slot_owner, minlength=net.n_nodes)
        self.slot_gather = np.full((net.n_nodes, max(1, int(n_fam.max()))), net.n_slots)
        fill = np.zeros(net.n_nodes, dtype=int)
        for f, o in enumerate(net.slot_owner):
            self.slot_gather[o, fill[o]] = f
            fill[o] += 1
        self.raw = net.tier == RAW
        self.lead = net.lead.astype(np.int64)


def _week(net: CompiledNetwork, m: _Matrices, st: _State, t: int, shocks: ScenarioShocks,
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance one week in place; returns (production, shipments, contract mask)."""
    lm = st.ring.shape[0]
    arrivals = st.ring[t % lm].copy()
    st.ring[t % lm] = 0.0
    st.pipe -= arrivals
    st.in_inv += arrivals @ m.a_slot

    down = shocks.node_down[:, :, t]
    st.streak = np.where(down, st.streak + 1, 0)
    contract = down & (net.reserve_frac > 0) & (st.streak > net.reserve_lag)
    capeff = np.where(down, np.where(contract, net.reserve_frac * net.q, 0.0), net.cap)
    padded = np.concatenate([st.in_inv, np.full((st.in_inv.shape[0], 1), np.inf)], axis=1)
    avail_in = padded[:, m.slot_gather].min(axis=2)
    target = np.where(net.is_market, shocks.demand[:, :, t],
                      np.maximum(net.q + net.base_out - st.out_inv, 0.0))
    prod = np.minimum(np.minimum(capeff, target), avail_in)
    st.in_inv -= prod[:, net.slot_owner]
    st.out_inv += np.where(net.is_market, 0.0, prod)

    position = st.in_inv + st.pipe @ m.a_slot
    req_slot = np.maximum(net.slot_target - position, 0.0)
    avail_e = (capeff[:, net.src] > 0) & ~shocks.lane_down[:, :, t]
    wa = net.share * avail_e
    denom = (wa @ m.a_slot)[:, net.slot]
    req_e = np.where(denom > 0, req_slot[:, net.slot] * wa / np.where(denom > 0, denom, 1.0), 0.0)
    requested = req_e @ m.a_src
    ratio = np.where(requested > 0, np.minimum(1.0, st.out_inv / np.where(requested > 0, requested, 1.0)), 0.0)
    ship = req_e * ratio[:, net.src]
    st.out_inv -= ship @ m.a_src
    st.ring[(t + m.lead) % lm, :, np.arange(net.n_edges)] += ship.T
    st.pipe += ship
    return prod, ship, contract


def simulate(net: CompiledNetwork, shocks: ScenarioShocks, cost: CostConfig,
             track_balances: bool = False) -> SimResult:
    """Simulate all scenarios in ``shocks`` on ``net`` and return profit components."""
    s, horizon = shocks.n_scenarios, shocks.horizon
    m = _Matrices(net)
    st = _initial_state(net, s)
    inv0 = _inventory_value(net, st)
    init = {"out": st.out_inv.copy(), "in": st.in_inv.copy(), "pipe": st.pipe.copy()}
    comp = {k: np.zeros(s) for k in ("revenue", "production", "transport", "expedite",
                                     "stockout", "holding", "reserve_exercise")}
    sums = {"prod": np.zeros((s, net.n_nodes)), "ship": np.zeros((s, net.n_edges)),
            "min_out": np.full(s, np.inf), "min_in": np.full(s, np.inf)}
    weekly_fill = np.zeros((s, horizon))
    mk = net.market_idx
    demand_total, sales_total = np.zeros(s), np.zeros(s)
    h_week = cost.holding_rate_annual / 52.0
    expedite_floor = cost.expedite_threshold * net.flow
    for t in range(horizon):
        prod, ship, contract = _week(net, m, st, t, shocks)
        sales, demand = prod[:, mk].sum(axis=1), shocks.demand[:, mk, t].sum(axis=1)
        weekly_fill[:, t] = sales / np.maximum(demand, 1e-12)
        demand_total += demand
        sales_total += sales
        comp["revenue"] += net.price * sales
        va_t = np.where(m.raw, net.va_cost, 0.0)[None, :] * shocks.commodity[:, t:t + 1] \
            + np.where(m.raw | net.is_market, 0.0, net.va_cost)[None, :]
        comp["production"] += (prod * va_t).sum(axis=1)
        comp["transport"] += ship @ net.unit_lane_cost
        comp["expedite"] += np.maximum(ship - expedite_floor, 0.0) @ net.expedite_cost
        comp["stockout"] += cost.stockout_penalty_frac * net.price * (demand - sales)
        comp["holding"] += h_week * (st.out_inv @ net.value + st.in_inv @ net.slot_value)
        comp["reserve_exercise"] += (prod * contract) @ net.reserve_unit_premium
        if track_balances:
            sums["prod"] += prod
            sums["ship"] += ship
            sums["min_out"] = np.minimum(sums["min_out"], st.out_inv.min(axis=1))
            sums["min_in"] = np.minimum(sums["min_in"], st.in_inv.min(axis=1))
    inv_change = _inventory_value(net, st) - inv0
    profit = (comp["revenue"] - comp["production"] - comp["transport"] - comp["expedite"]
              - comp["stockout"] - comp["holding"] - comp["reserve_exercise"]
              + inv_change - net.fixed_fee)
    comp["inventory_change"] = inv_change
    comp["fixed_fee"] = np.full(s, net.fixed_fee)
    balances: dict[str, np.ndarray] = {}
    if track_balances:
        balances = {**{f"init_{k}": v for k, v in init.items()},
                    "final_out": st.out_inv, "final_in": st.in_inv, "final_pipe": st.pipe,
                    **sums}
    return SimResult(profit=profit, components=comp, demand_total=demand_total,
                     sales_total=sales_total, weekly_fill=weekly_fill, balances=balances)
