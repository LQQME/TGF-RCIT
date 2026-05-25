from __future__ import annotations

import torch
from torch import nn


class GITEM(nn.Module):
    """Genomic Immunoregulatory Transformer Embedding Module."""

    def __init__(
        self,
        genomic_dim: int,
        hidden_dim: int,
        manifold_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.manifold_projection = nn.Sequential(
            nn.Linear(genomic_dim, manifold_dim),
            nn.LayerNorm(manifold_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.token_projection = nn.Linear(1, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, manifold_dim, hidden_dim))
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

    def forward(self, genomics: torch.Tensor) -> torch.Tensor:
        manifold = self.manifold_projection(genomics)
        tokens = self.token_projection(manifold.unsqueeze(-1)) + self.position
        encoded = self.encoder(tokens)
        return self.norm(encoded.mean(dim=1))
