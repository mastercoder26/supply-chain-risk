"""Single entry point: run every experiment and write results/ (+ dashboard.png).

Usage:
    python experiments/run_all.py            # full run (committed results)
    python experiments/run_all.py --quick    # smoke-test sized run (< 3 min)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supply_chain_risk.charts import build_chart_data  # noqa: E402
from supply_chain_risk.config import ExperimentConfig  # noqa: E402
from supply_chain_risk.pipeline import (  # noqa: E402
    analyse_main_network,
    describe_network,
    evaluate_strategies,
    run_cascade,
    run_gnn,
    targeting_comparison,
)
from supply_chain_risk.runtime import environment_info, select_device, setup_logging  # noqa: E402

log = logging.getLogger("run_all")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="small smoke-test configuration")
    p.add_argument("--device", default="auto", help="auto|cpu|mps|cuda (GNN training device)")
    p.add_argument("--out", default=str(ROOT / "results"), help="output directory")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    p.add_argument("--no-dashboard", action="store_true", help="skip dashboard rendering")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run all stages and write metrics.json, chart_data.json and dashboard.png."""
    args = parse_args(argv)
    setup_logging()
    torch.set_num_threads(args.threads)
    cfg = ExperimentConfig.quick() if args.quick else ExperimentConfig.full()
    device = select_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    stage: dict[str, float] = {}

    t0 = time.perf_counter()
    main_net = analyse_main_network(cfg)
    stage["main_network_criticality"] = time.perf_counter() - t0
    log.info("critical nodes %s | sourcing targets %s", main_net["critical"], main_net["targets"])

    t0 = time.perf_counter()
    strategies, nets = evaluate_strategies(cfg, main_net)
    stage["strategy_monte_carlo"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cascade = run_cascade(cfg, main_net, nets)
    stage["cascade"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    gnn = run_gnn(cfg, main_net, device)
    stage["gnn_dataset_and_training"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    targeting = targeting_comparison(cfg, main_net, gnn["main_pred"])
    stage["targeting_comparison"] = time.perf_counter() - t0

    metrics = {
        "project": "supply-chain-risk",
        "mode": "quick" if args.quick else "full",
        "seeds": {"master": cfg.seed, "main_network": cfg.seed, "node_criticality": cfg.seed + 11,
                  "lane_criticality": cfg.seed + 13, "strategy_mc": cfg.seed + 101,
                  "cascade": cfg.seed + 202, "gnn_init": cfg.seed,
                  "graph_datasets": "default_rng([master, split(1=train,2=val,3=test), i])"},
        "config": asdict(cfg),
        "environment": environment_info(device),
        "main_network": describe_network(main_net, gnn["main_pred"]),
        "critical_nodes": main_net["critical"],
        "critical_edges": main_net["critical_edges"],
        "strategy_targets": main_net["targets"],
        "strategies": strategies,
        "cascade": cascade,
        "gnn": gnn["summary"],
        "targeting_comparison": targeting,
        "stage_seconds": stage,
        "wall_time_seconds": time.perf_counter() - t_start,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "chart_data.json").write_text(json.dumps(build_chart_data(metrics), indent=1))
    log.info("wrote %s and %s (wall %.1fs)", out / "metrics.json", out / "chart_data.json",
             metrics["wall_time_seconds"])
    if not args.no_dashboard:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "render_dashboard.py"),
                        "--input", str(out / "chart_data.json"),
                        "--output", str(out / "dashboard.png")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
