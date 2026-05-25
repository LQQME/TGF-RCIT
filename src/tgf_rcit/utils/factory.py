from __future__ import annotations

import torch

from tgf_rcit.losses import BCCLoss
from tgf_rcit.models import TGFRCIT


def build_model(config: dict) -> TGFRCIT:
    model_cfg = config["model"]
    return TGFRCIT(
        point_dim=model_cfg["point_dim"],
        genomic_dim=model_cfg["genomic_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        fusion_dim=model_cfg["fusion_dim"],
        dropout=model_cfg["dropout"],
        point_depth=model_cfg["point"]["depth"],
        point_heads=model_cfg["point"]["heads"],
        topology_dim=model_cfg["point"]["topology_dim"],
        genomic_depth=model_cfg["genomic"]["depth"],
        genomic_heads=model_cfg["genomic"]["heads"],
        manifold_dim=model_cfg["genomic"]["manifold_dim"],
        fusion_depth=model_cfg["fusion"]["depth"],
        fusion_heads=model_cfg["fusion"]["heads"],
    )


def build_loss(config: dict) -> BCCLoss:
    return BCCLoss(**config["loss"])


def build_optimizer(model: torch.nn.Module, config: dict) -> torch.optim.Optimizer:
    optim_cfg = config["optim"]
    if optim_cfg["name"].lower() != "adamw":
        raise ValueError(f"Unsupported optimizer: {optim_cfg['name']}")
    return torch.optim.AdamW(
        model.parameters(),
        lr=optim_cfg["lr"],
        weight_decay=optim_cfg["weight_decay"],
    )
