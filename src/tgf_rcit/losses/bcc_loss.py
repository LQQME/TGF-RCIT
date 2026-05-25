from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class BCCLoss(nn.Module):
    """Biological-Constrained Contrastive Loss for binary response prediction."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        compactness_weight: float = 0.25,
        separation_weight: float = 0.25,
        biological_weight: float = 0.5,
        margin: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.compactness_weight = compactness_weight
        self.separation_weight = separation_weight
        self.biological_weight = biological_weight
        self.margin = margin

    def forward(self, outputs: dict[str, torch.Tensor], labels: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = outputs["logits"]
        fused = outputs["fused_features"]
        labels = labels.float()

        bce = F.binary_cross_entropy_with_logits(logits, labels)
        compactness, separation = self._contrast_terms(fused, labels)
        biological = self._distribution_alignment(logits, labels)

        total = (
            self.bce_weight * bce
            + self.compactness_weight * compactness
            + self.separation_weight * separation
            + self.biological_weight * biological
        )
        return {
            "loss": total,
            "bce": bce.detach(),
            "compactness": compactness.detach(),
            "separation": separation.detach(),
            "biological": biological.detach(),
        }

    def _contrast_terms(self, features: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        distances = torch.cdist(features, features, p=2)
        same = labels[:, None].eq(labels[None, :])
        eye = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
        same = same & ~eye
        different = ~same & ~eye

        compactness = distances[same].mean() if same.any() else distances.new_tensor(0.0)
        if different.any():
            separation = F.relu(self.margin - distances[different]).mean()
        else:
            separation = distances.new_tensor(0.0)
        return compactness, separation

    @staticmethod
    def _distribution_alignment(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        sorted_probs = probs.sort().values
        sorted_labels = labels.sort().values
        return torch.mean(torch.abs(sorted_probs - sorted_labels))
