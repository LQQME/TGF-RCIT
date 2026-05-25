from __future__ import annotations

import torch
from torch import nn

from tgf_rcit.models.fusion import CMSTFM
from tgf_rcit.models.genomic_encoder import GITEM
from tgf_rcit.models.point_encoder import PCTATE


class TGFRCIT(nn.Module):
    """Full TGF-RCIT multimodal classifier."""

    def __init__(
        self,
        point_dim: int = 6,
        genomic_dim: int = 1500,
        hidden_dim: int = 256,
        fusion_dim: int = 256,
        dropout: float = 0.15,
        point_depth: int = 4,
        point_heads: int = 4,
        topology_dim: int = 32,
        genomic_depth: int = 3,
        genomic_heads: int = 4,
        manifold_dim: int = 256,
        fusion_depth: int = 2,
        fusion_heads: int = 4,
    ) -> None:
        super().__init__()
        self.point_encoder = PCTATE(
            point_dim=point_dim,
            hidden_dim=hidden_dim,
            topology_dim=topology_dim,
            depth=point_depth,
            heads=point_heads,
            dropout=dropout,
        )
        self.genomic_encoder = GITEM(
            genomic_dim=genomic_dim,
            hidden_dim=hidden_dim,
            manifold_dim=manifold_dim,
            depth=genomic_depth,
            heads=genomic_heads,
            dropout=dropout,
        )
        self.fusion = CMSTFM(
            hidden_dim=hidden_dim,
            fusion_dim=fusion_dim,
            depth=fusion_depth,
            heads=fusion_heads,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(self, points: torch.Tensor, genomics: torch.Tensor) -> dict[str, torch.Tensor]:
        point_features = self.point_encoder(points)
        genomic_features = self.genomic_encoder(genomics)
        fused_features = self.fusion(point_features, genomic_features)
        logits = self.classifier(fused_features).squeeze(-1)
        return {
            "logits": logits,
            "point_features": point_features,
            "genomic_features": genomic_features,
            "fused_features": fused_features,
        }
