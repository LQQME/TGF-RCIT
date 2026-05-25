from __future__ import annotations

import argparse

import numpy as np
import torch
from tqdm import tqdm

from tgf_rcit.data import build_dataloader
from tgf_rcit.utils.config import load_config
from tgf_rcit.utils.factory import build_model
from tgf_rcit.utils.metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TGF-RCIT.")
    parser.add_argument("--config", default="configs/tgf_rcit.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = build_dataloader(
        manifest=config["data"]["manifest"],
        split=args.split,
        batch_size=config["data"]["batch_size"],
        point_count=config["data"]["point_count"],
        num_workers=config["data"]["num_workers"],
        shuffle=False,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"evaluate {args.split}"):
            outputs = model(batch["points"].to(device), batch["genomics"].to(device))
            probabilities.append(torch.sigmoid(outputs["logits"]).cpu().numpy())
            labels.append(batch["label"].numpy())

    metrics = binary_metrics(
        labels=np.concatenate(labels).astype(int),
        probabilities=np.concatenate(probabilities),
        threshold=config["eval"]["threshold"],
    )
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
