from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class MultimodalCCRCCDataset(Dataset):
    """Dataset for paired tumor point clouds, genomic vectors, and response labels."""

    def __init__(self, manifest: str | Path, split: str, point_count: int | None = None) -> None:
        self.manifest_path = Path(manifest)
        self.root = self.manifest_path.parent
        frame = pd.read_csv(self.manifest_path)
        self.frame = frame[frame["split"] == split].reset_index(drop=True)
        self.point_count = point_count

        required = {"sample_id", "point_cloud_path", "genomic_path", "label", "split"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        points = np.load(self._resolve(row["point_cloud_path"])).astype("float32")
        genomics = np.load(self._resolve(row["genomic_path"])).astype("float32")

        if self.point_count is not None:
            points = self._fit_point_count(points, self.point_count)

        return {
            "sample_id": str(row["sample_id"]),
            "points": torch.from_numpy(points),
            "genomics": torch.from_numpy(genomics),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
        }

    def _resolve(self, path_value: str) -> Path:
        path = Path(path_value)
        return path if path.is_absolute() else self.root / path

    @staticmethod
    def _fit_point_count(points: np.ndarray, point_count: int) -> np.ndarray:
        if len(points) == point_count:
            return points
        if len(points) > point_count:
            indices = np.linspace(0, len(points) - 1, point_count).astype(np.int64)
            return points[indices]

        pad_count = point_count - len(points)
        pad = np.repeat(points[-1:, :], pad_count, axis=0)
        return np.concatenate([points, pad], axis=0)


def build_dataloader(
    manifest: str | Path,
    split: str,
    batch_size: int,
    point_count: int | None = None,
    num_workers: int = 0,
    shuffle: bool | None = None,
) -> DataLoader:
    dataset = MultimodalCCRCCDataset(manifest, split=split, point_count=point_count)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
