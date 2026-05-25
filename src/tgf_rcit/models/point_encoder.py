from __future__ import annotations

import torch
from torch import nn


class TopologyDescriptor(nn.Module):
    """Lightweight topology descriptor projection.

    Full persistent homology can be precomputed offline and concatenated to point
    features. This module provides a differentiable fallback using global
    geometry statistics so the model interface remains stable.
    """

    def __init__(self, point_dim: int, topology_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(point_dim * 4, topology_dim),
            nn.ReLU(inplace=True),
            nn.Linear(topology_dim, topology_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        mean = points.mean(dim=1)
        std = points.std(dim=1)
        max_values = points.max(dim=1).values
        min_values = points.min(dim=1).values
        stats = torch.cat([mean, std, max_values, min_values], dim=-1)
        return self.proj(stats)


class PCTATE(nn.Module):
    """Point Cloud Topological-Attention Transformer Encoder."""

    def __init__(
        self,
        point_dim: int,
        hidden_dim: int,
        topology_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.topology = TopologyDescriptor(point_dim, topology_dim)
        self.point_proj = nn.Linear(point_dim + topology_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        topology = self.topology(points).unsqueeze(1).expand(-1, points.size(1), -1)
        features = torch.cat([points, topology], dim=-1)
        encoded = self.encoder(self.point_proj(features))
        return self.norm(encoded.mean(dim=1))
