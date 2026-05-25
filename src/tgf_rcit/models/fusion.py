from __future__ import annotations

import torch
from torch import nn


class CMSTFM(nn.Module):
    """Cross-Modal Synergistic Transformer Fusion Module."""

    def __init__(self, hidden_dim: int, fusion_dim: int, depth: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.point_proj = nn.Linear(hidden_dim, fusion_dim)
        self.genomic_proj = nn.Linear(hidden_dim, fusion_dim)
        self.coupling = nn.Sequential(
            nn.Linear(fusion_dim * 4, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 2),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=heads,
            dim_feedforward=fusion_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(fusion_dim)

    def forward(self, point_features: torch.Tensor, genomic_features: torch.Tensor) -> torch.Tensor:
        point = self.point_proj(point_features)
        genomic = self.genomic_proj(genomic_features)
        pair = torch.cat([point, genomic, torch.abs(point - genomic), point * genomic], dim=-1)
        weights = torch.softmax(self.coupling(pair), dim=-1)
        tokens = torch.stack([weights[:, 0:1] * point, weights[:, 1:2] * genomic], dim=1)
        fused = self.encoder(tokens).mean(dim=1)
        return self.norm(fused)
