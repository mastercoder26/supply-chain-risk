"""GNN surrogate, features and ranking metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from supply_chain_risk.centrality import centrality_scores, precision_at_k, spearman
from supply_chain_risk.dataset import make_dataset
from supply_chain_risk.features import FEATURE_NAMES, to_pyg
from supply_chain_risk.gnn import DirectedSAGE, FeatureScaler, train_gnn


def test_feature_matrix_shape(net, cfg):
    data = to_pyg(net, cfg.shocks)
    assert data.x.shape == (net.n_nodes, len(FEATURE_NAMES))
    assert torch.isfinite(data.x).all()
    assert data.edge_index.shape == (2, net.n_edges)
    assert int(data.mask.sum()) == int((~net.is_market).sum())


def test_forward_shapes(net, cfg):
    data = to_pyg(net, cfg.shocks)
    model = DirectedSAGE(data.x.shape[1], hidden=16, layers=3, dropout=0.0)
    out = model(data.x, data.edge_index)
    assert out.shape == (net.n_nodes,)


def test_training_reduces_loss(cfg):
    small = replace(cfg, label_scenarios=8, gnn=replace(cfg.gnn, epochs=40, patience=1000, hidden=32))
    samples = make_dataset(small, 8, split_seed=11)
    scaler = FeatureScaler.fit([s.data for s in samples])
    data = [scaler.apply(s.data) for s in samples]
    _, hist = train_gnn(data[:6], data[6:], small.gnn, torch.device("cpu"), seed=0)
    assert hist[-1]["train_mse"] < 0.7 * hist[0]["train_mse"]


def test_labels_cover_supply_nodes_only(cfg):
    s = make_dataset(replace(cfg, label_scenarios=4), 1, split_seed=12)[0]
    assert np.isnan(s.criticality[s.net.is_market]).all()
    assert np.isfinite(s.criticality[~s.net.is_market]).all()


def test_precision_at_k_with_ties():
    true = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert precision_at_k(true, true, 2) == 1.0
    # all predictions tied -> expected precision equals k/n chance level per slot
    assert precision_at_k(np.zeros(5), true, 2) == pytest.approx(2 / 5)
    # one clear winner plus a 2-way tie for the last slot
    assert precision_at_k(np.array([9.0, 1.0, 1.0, 0.0, 0.0]), true, 2) == pytest.approx(0.75)


def test_spearman_edge_cases():
    assert spearman(np.arange(5.0), np.arange(5.0)) == pytest.approx(1.0)
    assert spearman(np.ones(5), np.arange(5.0)) == 0.0


def test_centrality_scores_cover_all_nodes(net):
    scores = centrality_scores(net)
    for v in scores.values():
        assert v.shape == (net.n_nodes,)
        assert np.isfinite(v).all()
