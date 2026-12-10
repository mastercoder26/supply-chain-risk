"""Directed GraphSAGE surrogate that predicts node criticality from graph features."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

from .centrality import spearman
from .config import GNNConfig

log = logging.getLogger(__name__)


class DirectedSAGE(nn.Module):
    """GraphSAGE with separate upstream/downstream aggregators and jumping knowledge.

    Each layer: ``h <- h + relu(LN(SAGE_down(h) + SAGE_up(h)))`` where SAGE_down
    aggregates from suppliers (edge direction) and SAGE_up from customers (reversed).
    The readout MLP sees the concatenation of all layer outputs.
    """

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.down = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(layers))
        self.up = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.Linear(hidden * (layers + 1), hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return one criticality score per node, shape (num_nodes,)."""
        rev = edge_index.flip(0)
        h = self.encode(x)
        outs = [h]
        for down, up, norm in zip(self.down, self.up, self.norms):
            h = h + self.dropout(torch.relu(norm(down(h, edge_index) + up(h, rev))))
            outs.append(h)
        return self.readout(torch.cat(outs, dim=1)).squeeze(-1)


@dataclass(frozen=True)
class FeatureScaler:
    """Feature standardisation fitted on training graphs only."""

    mean: torch.Tensor
    std: torch.Tensor
    y_scale: float

    @staticmethod
    def fit(graphs: list[Data]) -> FeatureScaler:
        """Fit per-feature mean/std and the target scale on ``graphs``."""
        x = torch.cat([g.x for g in graphs])
        y = torch.cat([g.y[g.mask] for g in graphs])
        return FeatureScaler(x.mean(0), x.std(0).clamp_min(1e-6), float(y.std().clamp_min(1e-9)))

    def apply(self, g: Data) -> Data:
        """Return a standardised copy of ``g`` (targets divided by ``y_scale``)."""
        out = g.clone()
        out.x = (g.x - self.mean) / self.std
        if getattr(g, "y", None) is not None:
            out.y = g.y / self.y_scale
        return out


def _epoch_loss(model: DirectedSAGE, loader: DataLoader, device: torch.device,
                opt: torch.optim.Optimizer | None) -> float:
    model.train(opt is not None)
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        with torch.set_grad_enabled(opt is not None):
            pred = model(batch.x, batch.edge_index)
            loss = torch.mean((pred[batch.mask] - batch.y[batch.mask]) ** 2)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
        n = int(batch.mask.sum())
        total += loss.item() * n
        count += n
    return total / max(count, 1)


@torch.no_grad()
def predict(model: DirectedSAGE, graphs: list[Data], device: torch.device) -> list[np.ndarray]:
    """Predict (scaled) criticality for every node of each graph."""
    model.eval()
    return [model(g.x.to(device), g.edge_index.to(device)).cpu().numpy() for g in graphs]


def mean_spearman(model: DirectedSAGE, graphs: list[Data], device: torch.device) -> float:
    """Average per-graph Spearman correlation on supply nodes."""
    preds = predict(model, graphs, device)
    return float(np.mean([spearman(p[g.mask.numpy()], g.y[g.mask].numpy())
                          for p, g in zip(preds, graphs)]))


def train_gnn(train: list[Data], val: list[Data], cfg: GNNConfig, device: torch.device,
              seed: int) -> tuple[DirectedSAGE, list[dict[str, float]]]:
    """Train with Adam/MSE; keep the weights with the best validation Spearman.

    ``train``/``val`` must already be standardised with a :class:`FeatureScaler`.
    """
    torch.manual_seed(seed)
    model = DirectedSAGE(train[0].x.shape[1], cfg.hidden, cfg.layers, cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=cfg.batch_graphs, shuffle=True, generator=gen)
    val_loader = DataLoader(val, batch_size=len(val))
    history: list[dict[str, float]] = []
    best, best_state, since = -np.inf, copy.deepcopy(model.state_dict()), 0
    for epoch in range(cfg.epochs):
        tr = _epoch_loss(model, loader, device, opt)
        va = _epoch_loss(model, val_loader, device, None)
        rho = mean_spearman(model, val, device)
        history.append({"epoch": epoch, "train_mse": tr, "val_mse": va, "val_spearman": rho})
        if epoch % 25 == 0:
            log.info("epoch %d train_mse %.4f val_mse %.4f val_rho %.3f", epoch, tr, va, rho)
        if rho > best:
            best, best_state, since = rho, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
        if since >= cfg.patience:
            log.info("early stop at epoch %d (best val rho %.3f)", epoch, best)
            break
    model.load_state_dict(best_state)
    return model, history
