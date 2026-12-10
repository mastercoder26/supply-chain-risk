"""End-to-end smoke test of ``experiments/run_all.py --quick``."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_all_quick(tmp_path):
    run_all = _load("run_all", ROOT / "experiments" / "run_all.py")
    assert run_all.main(["--quick", "--out", str(tmp_path), "--device", "cpu"]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    chart = json.loads((tmp_path / "chart_data.json").read_text())
    assert (tmp_path / "dashboard.png").stat().st_size > 50_000

    renderer = _load("render_dashboard", ROOT / "scripts" / "render_dashboard.py")
    renderer.validate_chart_data(chart)
    panels = chart["panels"]
    assert [p["kind"] for p in panels] == ["network", "dist", "bar", "scatter", "bar", "line"]
    assert [p["title"][:3] for p in panels] == ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    assert len(panels[0]["nodes"]) <= 40 and len(panels[1]["counts"]) <= 40
    assert all(len(s["x"]) <= 60 for s in panels[5]["series"])

    for key in ("seeds", "environment", "wall_time_seconds", "strategies", "gnn", "cascade"):
        assert key in metrics
    base = metrics["strategies"]["baseline"]
    assert len(base["profits"]) == metrics["config"]["n_scenarios"]
    assert base["total"]["cvar"] >= base["total"]["var"]
    assert metrics["environment"]["packages"]["torch_geometric"] != "not installed"
