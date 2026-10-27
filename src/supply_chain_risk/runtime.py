"""Runtime helpers: logging, device selection, environment capture, JSON rounding."""

from __future__ import annotations

import logging
import math
import os
import platform
import subprocess
from importlib import metadata
from typing import Any

import torch

PACKAGES: tuple[str, ...] = ("numpy", "scipy", "networkx", "torch", "torch_geometric", "matplotlib")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with timestamps."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


def select_device(override: str | None = None) -> torch.device:
    """Pick ``cuda`` -> ``mps`` -> ``cpu`` unless ``override`` names a device."""
    if override and override != "auto":
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_name() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True, check=True, timeout=5)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or "unknown"


def environment_info(device: torch.device) -> dict[str, Any]:
    """Package versions and hardware description for metrics.json."""
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "packages": versions,
    }


def round_sig(value: Any, sig: int = 4) -> Any:
    """Recursively round floats to ``sig`` significant digits (for chart JSON)."""
    if isinstance(value, dict):
        return {k: round_sig(v, sig) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_sig(v, sig) for v in value]
    if isinstance(value, float):
        if value == 0.0 or not math.isfinite(value):
            return value
        return round(value, sig - 1 - int(math.floor(math.log10(abs(value)))))
    return value
