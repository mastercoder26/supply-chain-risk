"""Graph features for the GNN surrogate (computed from structure/attributes only,
never from simulation output)."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from .compiled import CompiledNetwork
from .config import N_TIERS, ShockConfig

FEATURE_NAMES: tuple[str, ...] = tuple(f"tier_{i}" for i in range(N_TIERS)) + (
    "throughput_share", "capacity_slack", "n_input_families", "frac_single_sourced_inputs",
    "frac_sole_supplier_out", "mean_out_share", "out_cover_weeks", "in_cover_weeks",
    "mean_in_lead", "mean_out_lead", "annual_outage_rate", "regional_rate", "value_share",
    "log_in_degree", "log_out_degree", "reserve_frac",
)


def _seg_mean(values: np.ndarray, index: np.ndarray, n: int) -> np.ndarray:
    tot = np.bincount(index, weights=values, minlength=n)
    cnt = np.bincount(index, minlength=n)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)


def node_features(net: CompiledNetwork, shocks: ShockConfig) -> np.ndarray:
    """Return an (N, len(FEATURE_NAMES)) float32 feature matrix."""
    n = net.n_nodes
    q = net.q
    onehot = np.eye(N_TIERS)[net.tier]
    slack = np.where(net.is_market, 0.0, net.cap / np.maximum(q, 1e-9) - 1.0)
    n_fam = np.bincount(net.slot_owner, minlength=n).astype(float)
    members = np.bincount(net.slot, minlength=net.n_slots)
    single_in = _seg_mean((members == 1).astype(float), net.slot_owner, n)
    sole_out = _seg_mean((net.share >= 0.999).astype(float), net.src, n)
    out_share = _seg_mean(net.share, net.src, n)
    slot_lead = np.bincount(net.slot, weights=net.share * net.lead, minlength=net.n_slots)
    in_cover_slot = (net.slot_target - q[net.slot_owner] * slot_lead) / np.maximum(q[net.slot_owner], 1e-9)
    region_rate = np.asarray(shocks.region_weekly_event_prob)[net.region] * shocks.region_node_hit_prob
    cols = [
        q / net.demand_mean.sum(),
        slack,
        n_fam,
        single_in,
        sole_out,
        out_share,
        net.base_out / np.maximum(q, 1e-9),
        _seg_mean(in_cover_slot, net.slot_owner, n),
        _seg_mean(net.lead.astype(float), net.dst, n),
        _seg_mean(net.lead.astype(float), net.src, n),
        52.0 * net.hazard,
        52.0 * np.where(net.is_market, 0.0, region_rate),
        net.value / net.price,
        np.log1p(np.bincount(net.dst, minlength=n)),
        np.log1p(np.bincount(net.src, minlength=n)),
        net.reserve_frac,
    ]
    return np.concatenate([onehot, np.stack(cols, axis=1)], axis=1).astype(np.float32)


def to_pyg(net: CompiledNetwork, shocks: ShockConfig, target: np.ndarray | None = None) -> Data:
    """Convert a compiled network (+ optional node targets) to a PyG ``Data`` object.

    ``mask`` marks supply nodes (non-markets), the only nodes with criticality labels.
    """
    data = Data(
        x=torch.from_numpy(node_features(net, shocks)),
        edge_index=torch.from_numpy(np.stack([net.src, net.dst])).long(),
        mask=torch.from_numpy(~net.is_market),
    )
    if target is not None:
        data.y = torch.from_numpy(np.asarray(target, dtype=np.float32))
    return data
