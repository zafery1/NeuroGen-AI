"""``ManifestDataset``: the one Dataset class every component uses."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import torch
from torch.utils.data import Dataset

from neurogen.common.config import REPO_ROOT
from neurogen.common.image_io import load_grayscale, uint8_to_tensor
from neurogen.common.manifest import read_manifest, select_rows, validate_manifest


class ManifestDataset(Dataset):
    """Images and labels described by a manifest.

    Each item is ``(image, label)`` — or ``(image, label, image_id)`` when
    ``return_ids=True`` — where ``image`` is ``float32 [1, H, W]`` in ``[-1, 1]``
    and ``label`` is a ``torch.long`` scalar.

    Examples::

        # Member 2: GAN training data (real train only)
        ds = ManifestDataset(real_csv, image_size=64, splits=["train"], sources=["real"])

        # Member 5: real + QA-passed GAN images for training
        ds = ManifestDataset(combined_df, image_size=64, splits=["train"],
                             require_quality_passed=True, transform=augment)

    Args:
        manifest: Path to a manifest CSV or an already-loaded DataFrame.
        image_size: Expected height and width. A mismatch raises ``ValueError``
            (it usually means the wrong ``{image_size}`` directory was used).
        root: Directory that ``image_path`` is relative to. Defaults to the repo root.
        splits / sources / require_quality_passed: Row filters, see
            :func:`neurogen.common.manifest.select_rows`.
        transform: Optional callable applied to the ``[1, H, W]`` tensor.
        return_ids: Also return ``image_id`` (useful for QA and Grad-CAM).
    """

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        image_size: int,
        root: str | Path | None = None,
        splits: Iterable[str] | None = None,
        sources: Iterable[str] | None = None,
        require_quality_passed: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        return_ids: bool = False,
    ) -> None:
        if isinstance(manifest, pd.DataFrame):
            validate_manifest(manifest)
            df = manifest
        else:
            df = read_manifest(manifest)
        self.df = select_rows(df, splits, sources, require_quality_passed)
        self.image_size = image_size
        self.root = Path(root) if root is not None else REPO_ROOT
        self.transform = transform
        self.return_ids = return_ids

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> list[int]:
        """All labels (e.g. for class weights or a WeightedRandomSampler)."""
        return self.df["label"].astype(int).tolist()

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = load_grayscale(self.root / row["image_path"])
        if image.shape != (self.image_size, self.image_size):
            raise ValueError(
                f"{row['image_path']} has shape {image.shape}, expected "
                f"({self.image_size}, {self.image_size}); check project.image_size and paths"
            )
        tensor = uint8_to_tensor(image)
        if self.transform is not None:
            tensor = self.transform(tensor)
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        if self.return_ids:
            return tensor, label, str(row["image_id"])
        return tensor, label
