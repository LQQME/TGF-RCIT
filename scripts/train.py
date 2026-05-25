from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from tgf_rcit.data import build_dataloader
from tgf_rcit.utils.config import load_config
from tgf_rcit.utils.factory import build_loss, build_model, build_optimizer
from tgf_rcit.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TGF-RCIT.")
    parser.add_argument("--config", default="configs/tgf_rcit.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config["project"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config["project"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = build_dataloader(
        manifest=config["data"]["manifest"],
        split="train",
        batch_size=config["data"]["batch_size"],
        point_count=config["data"]["point_count"],
        num_workers=config["data"]["num_workers"],
    )

    model = build_model(config).to(device)
    criterion = build_loss(config)
    optimizer = build_optimizer(model, config)

    best_loss = float("inf")
    for epoch in range(1, config["optim"]["epochs"] + 1):
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            points = batch["points"].to(device)
            genomics = batch["genomics"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(points, genomics)
            loss_dict = criterion(outputs, labels)
            loss_dict["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["optim"]["grad_clip"])
            optimizer.step()
            running += float(loss_dict["loss"].item())

        epoch_loss = running / max(len(train_loader), 1)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save({"model": model.state_dict(), "config": config}, output_dir / "best.pt")
        print(f"epoch={epoch} train_loss={epoch_loss:.6f} best_loss={best_loss:.6f}")


if __name__ == "__main__":
    main()
