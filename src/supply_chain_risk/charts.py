"""Build ``results/chart_data.json`` (6 panels, shared chart contract) from metrics."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np

from .config import N_TIERS
from .runtime import round_sig

TIER_COLORS = ("#33658A", "#2A9D8F", "#E09F3E", "#5E548E", "#6C757D", "#E76F51")
CRIMSON = "#C83E4D"
METHOD_LABELS = {"gnn": "GNN", "betweenness": "betweenness", "pagerank_rev": "PR (rev)",
                 "pagerank_fwd": "PR (fwd)", "degree": "degree", "throughput": "throughput"}
FRONTIER_ORDER = ("baseline", "dual sourcing", "regional diversif.", "safety stock", "capacity reserve")
STRATEGY_COLORS = {"baseline": CRIMSON, "dual sourcing": "#33658A", "safety stock": "#2A9D8F",
                   "regional diversif.": "#E09F3E", "capacity reserve": "#5E548E"}


def _layout(nodes: list[dict], edges: list[dict]) -> dict[str, tuple[float, float]]:
    """Layered layout: x by tier, y ordered by barycentre of suppliers (fewer crossings)."""
    preds: dict[str, list[str]] = {n["name"]: [] for n in nodes}
    for e in edges:
        preds[e["dst"]].append(e["src"])
    pos: dict[str, tuple[float, float]] = {}
    for t in range(N_TIERS):
        tier_nodes = [n["name"] for n in nodes if n["tier"] == t]
        if t > 0:
            tier_nodes.sort(key=lambda n: float(np.mean([pos[p][1] for p in preds[n]])) if preds[n] else 0.5)
        k = len(tier_nodes)
        for i, name in enumerate(tier_nodes):
            y = 0.5 if k == 1 else 0.04 + 0.92 * i / (k - 1)
            pos[name] = (t / (N_TIERS - 1), y)
    return pos


def panel_network(m: dict[str, Any]) -> dict[str, Any]:
    """(a) topology coloured by tier; node size ~ MC criticality; crimson = top-5."""
    net = m["main_network"]
    nodes, edges = net["nodes"], net["edges"]
    pos = _layout(nodes, edges)
    crit_max = max(max(n["criticality_mc"] or 0.0 for n in nodes), 1e-9)
    critical = set(m["critical_nodes"])
    flow_max = max(e["flow"] for e in edges)
    crit_edges = set(m["critical_edges"])
    out_nodes = []
    for n in nodes:
        c = max(n["criticality_mc"] or 0.0, 0.0)
        out_nodes.append({
            "id": n["name"], "x": pos[n["name"]][0], "y": pos[n["name"]][1],
            "size": 6.0 + 34.0 * c / crit_max, "group": n["tier"], "label": n["name"],
            "color": CRIMSON if n["name"] in critical else TIER_COLORS[n["tier"]],
        })
    out_edges = [{"source": e["src"], "target": e["dst"], "weight": 0.05 + 0.6 * e["flow"] / flow_max,
                  "critical": f"{e['src']}->{e['dst']}" in crit_edges} for e in edges]
    return {"kind": "network",
            "title": "(a) Supply topology: crimson = top-5 MC-critical",
            "x_label": "", "y_label": "", "nodes": out_nodes, "edges": out_edges}


def panel_loss_dist(m: dict[str, Any], bins: int = 40) -> dict[str, Any]:
    """(b) baseline loss distribution with E[L], VaR95 and CVaR95 markers."""
    base = m["strategies"]["baseline"]
    losses = (m["main_network"]["calm_profit"] - np.asarray(base["profits"])) / 1e6
    counts, edges = np.histogram(losses, bins=bins)
    t = base["total"]
    n = len(losses)
    return {"kind": "dist", "title": f"(b) Baseline annual loss, {n // 1000}k MC scenarios",
            "x_label": "Loss vs disruption-free year ($M)", "y_label": "Scenarios",
            "bin_edges": edges.tolist(), "counts": counts.tolist(),
            "markers": [{"x": t["var"] / 1e6, "label": "VaR95"},
                        {"x": t["expected_loss"] / 1e6, "label": "E[L]"},
                        {"x": t["cvar"] / 1e6, "label": "CVaR95"}]}


def panel_strategy_risk(m: dict[str, Any]) -> dict[str, Any]:
    """(c) disruption-caused expected loss and CVaR95 per strategy (paired scenarios)."""
    names = list(m["strategies"])
    d = [m["strategies"][n]["disruption"] for n in names]
    return {"kind": "bar", "title": "(c) Disruption-caused loss per strategy (paired MC)",
            "x_label": "Strategy", "y_label": "Loss ($M / yr)", "groups": names,
            "series": [{"name": "Expected loss", "values": [x["expected_loss"] / 1e6 for x in d]},
                       {"name": "CVaR95", "values": [x["cvar"] / 1e6 for x in d]}]}


def panel_frontier(m: dict[str, Any]) -> dict[str, Any]:
    """(d) mitigation cost vs expected profit per strategy."""
    order = [n for n in FRONTIER_ORDER if n in m["strategies"]]  # order sets label offsets
    pts = [{"x": m["strategies"][n]["mitigation_cost"] / 1e6,
            "y": m["strategies"][n]["total"]["expected_profit"] / 1e6,
            "label": n, "size": 70, "color": STRATEGY_COLORS[n]} for n in order]
    return {"kind": "scatter", "title": "(d) Strategy frontier: mitigation cost vs expected profit",
            "x_label": "Mitigation cost ($M / yr, calm-year profit reduction)",
            "y_label": "Expected annual profit ($M)", "points": pts, "connect_in_x_order": False}


def panel_ranking(m: dict[str, Any]) -> dict[str, Any]:
    """(e) criticality ranking quality on held-out graphs."""
    test = m["gnn"]["test"]
    methods = [k for k in METHOD_LABELS if k in test]
    k = m["gnn"]["top_k"]
    return {"kind": "bar",
            "title": f"(e) Criticality ranking on {m['gnn']['n_test_graphs']} held-out graphs",
            "x_label": "Method", "y_label": "Score (mean over graphs)",
            "groups": [METHOD_LABELS[x] for x in methods],
            "series": [{"name": "Spearman rho", "values": [test[x]["spearman_mean"] for x in methods]},
                       {"name": f"top-{k} precision", "values": [test[x]["precision_mean"] for x in methods]}]}


def panel_cascade(m: dict[str, Any]) -> dict[str, Any]:
    """(f) weekly demand fulfilment after a forced outage of the top tier-1 node."""
    c = m["cascade"]
    series = [{"name": name, "x": c["weeks_after_start"], "y": ys, "dashed": name == "baseline",
               "color": STRATEGY_COLORS.get(name, TIER_COLORS[i % len(TIER_COLORS)])}
              for i, (name, ys) in enumerate(c["fill_pct"].items())]
    return {"kind": "line",
            "title": f"(f) Cascade: {c['duration']}-week outage of tier-1 {c['node']} (top critical)",
            "x_label": "Weeks after disruption start", "y_label": "Demand fulfilled (%)",
            "series": series}


def build_chart_data(m: dict[str, Any]) -> dict[str, Any]:
    """Assemble the full chart_data.json payload (floats rounded to 4 s.f.)."""
    panels = [panel_network(m), panel_loss_dist(m), panel_strategy_risk(m),
              panel_frontier(m), panel_ranking(m), panel_cascade(m)]
    return {
        "project": "supply-chain-risk",
        "title": "Supply Chain Risk: Monte Carlo disruption modelling, mitigation and GNN criticality",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "panels": round_sig(panels),
    }

