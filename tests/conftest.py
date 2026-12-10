"""Shared fixtures: a small deterministic network and its compiled form."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from supply_chain_risk.compiled import CompiledNetwork, compile_network
from supply_chain_risk.config import ExperimentConfig
from supply_chain_risk.network import generate_network


@pytest.fixture(scope="session")
def cfg() -> ExperimentConfig:
    return ExperimentConfig.quick()


@pytest.fixture(scope="session")
def graph(cfg: ExperimentConfig) -> nx.DiGraph:
    return generate_network(np.random.default_rng(cfg.seed), cfg.network, cfg.main_tier_sizes)


@pytest.fixture(scope="session")
def net(graph: nx.DiGraph, cfg: ExperimentConfig) -> CompiledNetwork:
    return compile_network(graph, cfg.network.modes, cfg.costs)
