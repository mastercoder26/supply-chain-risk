"""Experiment stages used by ``experiments/run_all.py``; each returns JSON-ready dicts."""

from __future__ import annotations

import logging
import time
from typing import Any

import networkx as nx
import numpy as np
import torch

from .centrality import BASELINE_NAMES, centrality_scores, precision_at_k, spearman
from .compiled import CompiledNetwork, compile_network
from .config import ASSEMBLER, MODE_NAMES, REGION_NAMES, TIER1, TIER_NAMES, ExperimentConfig
from .dataset import GraphSample, annual_revenue, make_dataset
from .features import to_pyg
from .gnn import FeatureScaler, predict, train_gnn
from .montecarlo import calm_profit, cascade_fill, forced_outage_impact, run_mc
from .network import generate_network
from .risk import disruption_summary, risk_summary
from .strategies import build_strategies, capacity_reserve

log = logging.getLogger(__name__)


def _top(names: list[str], scores: np.ndarray, k: int) -> list[str]:
    return [names[i] for i in np.argsort(-scores, kind="stable")[:k]]


def analyse_main_network(cfg: ExperimentConfig) -> dict[str, Any]:
    """Generate the focal network and estimate node and lane criticality by MC."""
    g = generate_network(np.random.default_rng(cfg.seed), cfg.network, cfg.main_tier_sizes)
    net = compile_network(g, cfg.network.modes, cfg.costs)
    supply = np.flatnonzero(~net.is_market)
    crit = np.full(net.n_nodes, np.nan)
    crit_se = np.full(net.n_nodes, np.nan)
    crit[supply], crit_se[supply] = forced_outage_impact(net, cfg, supply.tolist(),
                                                         cfg.crit_scenarios, cfg.seed + 11)
    lane, lane_se = forced_outage_impact(net, cfg, list(range(net.n_edges)),
                                         cfg.crit_scenarios, cfg.seed + 13, on_lanes=True)
    names = list(net.node_names)
    sup_names = [names[i] for i in supply]
    critical = _top(sup_names, crit[supply], 5)
    sourcing = [i for i in supply if net.tier[i] <= ASSEMBLER]
    targets = _top([names[i] for i in sourcing], crit[sourcing], cfg.strategy.k_critical)
    edge_names = [f"{names[s]}->{names[d]}" for s, d in zip(net.src, net.dst)]
    return {"graph": g, "net": net, "crit": crit, "crit_se": crit_se, "lane": lane,
            "lane_se": lane_se, "critical": critical, "targets": targets,
            "critical_edges": _top(edge_names, lane, 5), "calm_profit": calm_profit(net, cfg)}


def describe_network(main: dict[str, Any], gnn_pred: np.ndarray | None) -> dict[str, Any]:
    """JSON description of the focal network with MC (and GNN) criticality."""
    net: CompiledNetwork = main["net"]
    pct = 100.0 / annual_revenue(net, 52)
    nodes = []
    for i, name in enumerate(net.node_names):
        c = main["crit"][i]
        nodes.append({
            "name": name, "tier": int(net.tier[i]), "tier_name": TIER_NAMES[net.tier[i]],
            "region": REGION_NAMES[net.region[i]], "q": float(net.q[i]),
            "capacity": None if net.is_market[i] else float(net.cap[i]),
            "weekly_hazard": float(net.hazard[i]), "unit_value": float(net.value[i]),
            "criticality_mc": None if np.isnan(c) else float(c),
            "criticality_se": None if np.isnan(c) else float(main["crit_se"][i]),
            "criticality_pct_revenue": None if np.isnan(c) else float(c * pct),
            "gnn_pred_pct_revenue": None if gnn_pred is None or net.is_market[i] else float(gnn_pred[i]),
        })
    names = net.node_names
    edges = [{"src": names[s], "dst": names[d], "mode": MODE_NAMES[mo], "share": float(sh),
              "flow": float(f), "lead_weeks": int(ld), "criticality_mc": float(lc),
              "criticality_se": float(ls)}
             for s, d, mo, sh, f, ld, lc, ls in zip(net.src, net.dst, net.mode, net.share, net.flow,
                                                    net.lead, main["lane"], main["lane_se"])]
    return {"nodes": nodes, "edges": edges, "price": net.price, "calm_profit": main["calm_profit"],
            "annual_revenue": annual_revenue(net, 52)}


def evaluate_strategies(
    cfg: ExperimentConfig, main: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, CompiledNetwork]]:
    """Monte Carlo evaluation of every strategy with common random numbers."""
    net: CompiledNetwork = main["net"]
    ref = main["calm_profit"]
    out: dict[str, Any] = {}
    nets: dict[str, CompiledNetwork] = {}
    for strat in build_strategies(main["graph"], net, main["targets"], cfg.strategy, cfg.shocks):
        snet = compile_network(strat.graph, cfg.network.modes, cfg.costs, price=net.price)
        own_calm = calm_profit(snet, cfg)
        t0 = time.perf_counter()
        mc = run_mc(snet, cfg, cfg.n_scenarios, cfg.seed + 101)
        out[strat.name] = {
            "actions": list(strat.actions), "fixed_fee": strat.fixed_fee,
            "calm_profit": own_calm, "mitigation_cost": ref - own_calm,
            "total": risk_summary(mc.profit, ref, cfg.alpha, cfg.risk_aversion),
            "disruption": disruption_summary(mc.profit, mc.profit_no_disruption, cfg.alpha),
            "fill_rate_mean": float(mc.fill_rate.mean()),
            "fill_rate_p5": float(np.quantile(mc.fill_rate, 0.05)),
            "components_mean": mc.components_mean,
            "mc_seconds": time.perf_counter() - t0,
            "profits": mc.profit.round(2).tolist(),
        }
        nets[strat.name] = snet
        log.info("%-18s E[profit]=%.3fM CVaR95(dis)=%.3fM cost=%.3fM fill=%.4f", strat.name,
                 out[strat.name]["total"]["expected_profit"] / 1e6,
                 out[strat.name]["disruption"]["cvar"] / 1e6, (ref - own_calm) / 1e6,
                 out[strat.name]["fill_rate_mean"])
    return out, nets


def run_cascade(cfg: ExperimentConfig, main: dict[str, Any], nets: dict[str, CompiledNetwork]) -> dict[str, Any]:
    """Weekly fulfilment after a forced outage of the most critical tier-1 node."""
    net: CompiledNetwork = main["net"]
    t1 = np.flatnonzero(net.tier == TIER1)
    node = int(t1[np.argmax(main["crit"][t1])])
    log.info("cascade node %s (in strategy targets: %s)", net.node_names[node],
             net.node_names[node] in main["targets"])
    weeks = (np.arange(cfg.horizon_weeks) - cfg.cascade_start_week).tolist()
    fill = {name: cascade_fill(snet, cfg, node, cfg.cascade_scenarios, cfg.seed + 202).tolist()
            for name, snet in nets.items()}
    return {"node": net.node_names[node], "node_in_strategy_targets": net.node_names[node] in main["targets"],
            "start": cfg.cascade_start_week,
            "duration": cfg.cascade_duration_weeks, "weeks_after_start": weeks, "fill_pct": fill,
            "min_fill_pct": {k: float(min(v)) for k, v in fill.items()},
            "lost_fill_pct_weeks": {k: float(np.sum(100.0 - np.asarray(v))) for k, v in fill.items()}}


def _rank_eval(samples: list[GraphSample], preds: list[np.ndarray], k: int) -> dict[str, Any]:
    per: dict[str, list[tuple[float, float]]] = {m: [] for m in ("gnn", *BASELINE_NAMES)}
    for s, p in zip(samples, preds):
        mask = ~s.net.is_market
        y = s.criticality[mask]
        scores = {**centrality_scores(s.net), "gnn": p}
        for method in per:
            per[method].append((spearman(scores[method][mask], y), precision_at_k(scores[method][mask], y, k)))
    out = {}
    for method, vals in per.items():
        arr = np.asarray(vals)
        out[method] = {"spearman_mean": float(arr[:, 0].mean()), "spearman_std": float(arr[:, 0].std()),
                       "precision_mean": float(arr[:, 1].mean()), "precision_std": float(arr[:, 1].std()),
                       "spearman_per_graph": arr[:, 0].tolist(), "precision_per_graph": arr[:, 1].tolist()}
    return out


def run_gnn(cfg: ExperimentConfig, main: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Build datasets, train the GNN surrogate and compare with centrality baselines."""
    t0 = time.perf_counter()
    train = make_dataset(cfg, cfg.n_train_graphs, 1)
    val = make_dataset(cfg, cfg.n_val_graphs, 2)
    test = make_dataset(cfg, cfg.n_test_graphs, 3)
    label_s = time.perf_counter() - t0
    scaler = FeatureScaler.fit([s.data for s in train])
    t0 = time.perf_counter()
    model, history = train_gnn([scaler.apply(s.data) for s in train], [scaler.apply(s.data) for s in val],
                               cfg.gnn, device, cfg.seed)
    train_s = time.perf_counter() - t0
    test_data = [scaler.apply(s.data) for s in test]
    model_cpu = model.to("cpu")
    t0 = time.perf_counter()
    preds = predict(model_cpu, test_data, torch.device("cpu"))
    infer_s = (time.perf_counter() - t0) / len(test)
    test_eval = _rank_eval(test, preds, cfg.gnn.top_k)
    net: CompiledNetwork = main["net"]
    main_pred = predict(model_cpu, [scaler.apply(to_pyg(net, cfg.shocks))], torch.device("cpu"))[0]
    main_pred = main_pred * scaler.y_scale
    mask = ~net.is_market
    main_y = main["crit"][mask] * 100.0 / annual_revenue(net, cfg.horizon_weeks)
    names = [n for n, m in zip(net.node_names, mask) if m]
    sizes = [s.net.n_nodes for s in train + val + test]
    return {
        "model": model_cpu, "scaler": scaler, "main_pred": main_pred,
        "summary": {
            "n_train_graphs": len(train), "n_val_graphs": len(val), "n_test_graphs": len(test),
            "graph_nodes_min": int(min(sizes)), "graph_nodes_max": int(max(sizes)),
            "label_scenarios_per_node": cfg.label_scenarios, "top_k": cfg.gnn.top_k,
            "history": history, "epochs_run": len(history),
            "best_val_spearman": float(max(h["val_spearman"] for h in history)),
            "test": test_eval,
            "main_graph": {"spearman": spearman(main_pred[mask], main_y),
                           f"precision_at_{cfg.gnn.top_k}": precision_at_k(main_pred[mask], main_y, cfg.gnn.top_k),
                           "gnn_top5": _top(names, main_pred[mask], 5), "mc_top5": _top(names, main_y, 5)},
            "timing": {"labelling_seconds_total": label_s,
                       "mc_label_seconds_per_graph": float(np.mean([s.label_seconds for s in test])),
                       "gnn_inference_seconds_per_graph_cpu": infer_s, "train_seconds": train_s,
                       "train_device": str(device)},
            "label_mean_se_pct": float(np.nanmean([np.nanmean(s.criticality_se) for s in test])),
        },
    }


def targeting_comparison(cfg: ExperimentConfig, main: dict[str, Any], gnn_pred: np.ndarray) -> dict[str, Any]:
    """Capacity-reserve contracts targeted by MC vs GNN vs betweenness (decision value)."""
    net: CompiledNetwork = main["net"]
    g: nx.DiGraph = main["graph"]
    names = list(net.node_names)
    sourcing = [i for i in range(net.n_nodes) if net.tier[i] <= ASSEMBLER]
    src_names = [names[i] for i in sourcing]
    btw = centrality_scores(net)["betweenness"]
    rankings = {"mc": main["crit"], "gnn": gnn_pred, "betweenness": btw}
    out = {}
    for label, score in rankings.items():
        targets = _top(src_names, np.asarray(score)[sourcing], cfg.strategy.k_critical)
        strat = capacity_reserve(g, net, targets, cfg.strategy)
        snet = compile_network(strat.graph, cfg.network.modes, cfg.costs, price=net.price)
        mc = run_mc(snet, cfg, cfg.n_scenarios, cfg.seed + 101)
        out[label] = {"targets": targets, "fee": strat.fixed_fee,
                      "total": risk_summary(mc.profit, main["calm_profit"], cfg.alpha, cfg.risk_aversion),
                      "disruption": disruption_summary(mc.profit, mc.profit_no_disruption, cfg.alpha)}
    return out
