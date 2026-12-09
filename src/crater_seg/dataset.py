"""PyTorch Dataset and physics-motivated augmentations for LROC WAC crater tiles."""

from __future__ import annotations
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = 0.449  # mean of RGB ImageNet means (0.485, 0.456, 0.406)
IMAGENET_STD = 0.226   # mean of RGB ImageNet stds (0.229, 0.224, 0.225)


def normalize_image(img_u8: np.ndarray) -> np.ndarray:
    """Scale uint8 image [0, 255] to float32 normalized for ResNet encoder."""
    x = img_u8.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def apply_illumination_and_scale_aug(
    img_u8: np.ndarray,
    interior: np.ndarray,
    rim: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mitigation augmentation for Step 4 robustness:
      - Random gain (0.65 - 1.35) & brightness offset (-20 to +20)
      - Random gamma (0.65 - 1.50)
      - Random directional linear shading ramp (simulating solar incidence gradient)
      - Random resolution degradation (downsample 1x-4x -> bicubic upsample)
      - Mild Gaussian noise (sigma 0-6)
    """
    x = img_u8.astype(np.float32) / 255.0

    # Random gamma
    if rng.random() < 0.7:
        gamma = float(rng.uniform(0.65, 1.50))
        x = np.power(np.clip(x, 0.0, 1.0), gamma)

    # Random gain & offset
    if rng.random() < 0.8:
        gain = float(rng.uniform(0.65, 1.35))
        bias = float(rng.uniform(-0.08, 0.08))
        x = x * gain + bias

    # Random directional illumination gradient
    if rng.random() < 0.6:
        h, w = x.shape
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        strength = float(rng.uniform(0.10, 0.35))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(w - 1, 1)) - 0.5
        yy = (yy / max(h - 1, 1)) - 0.5
        ramp = 1.0 + strength * (np.cos(angle) * xx + np.sin(angle) * yy)
        x = x * ramp

    x = np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)

    # Random resolution degradation (1x to 4x)
    if rng.random() < 0.5:
        factor = float(rng.choice([2.0, 3.0, 4.0]))
        h, w = x.shape
        small = cv2.resize(x, (max(16, int(round(w / factor))), max(16, int(round(h / factor)))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    # Mild sensor noise
    if rng.random() < 0.4:
        sigma = float(rng.uniform(1.0, 6.0))
        noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
        x = np.clip(x.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return x, interior, rim


class CraterTileDataset(Dataset):
    """Dataset of cached 256x256 lunar tiles and [interior, rim] masks."""

    def __init__(
        self,
        meta_df: pd.DataFrame,
        split: str,
        augment_geom: bool = False,
        augment_robust: bool = False,
        seed: int = 42,
        preload: bool = True,
    ):
        self.df = meta_df[meta_df["split"] == split].reset_index(drop=True)
        self.augment_geom = augment_geom
        self.augment_robust = augment_robust
        self.rng = np.random.default_rng(seed)
        self.preload = preload
        self._cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        if self.preload:
            self._cache = []
            for p in self.df["path"]:
                with np.load(p) as d:
                    self._cache.append((d["image"], d["interior"], d["rim"]))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        row = self.df.iloc[idx]
        if self._cache is not None:
            img, interior, rim = self._cache[idx]
        else:
            with np.load(row["path"]) as d:
                img, interior, rim = d["image"], d["interior"], d["rim"]

        if self.augment_geom:
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k)
                interior = np.rot90(interior, k)
                rim = np.rot90(rim, k)
            if self.rng.random() < 0.5:
                img = np.fliplr(img)
                interior = np.fliplr(interior)
                rim = np.fliplr(rim)
            if self.rng.random() < 0.5:
                img = np.flipud(img)
                interior = np.flipud(interior)
                rim = np.flipud(rim)

        if self.augment_robust:
            img, interior, rim = apply_illumination_and_scale_aug(img, interior, rim, self.rng)

        x = normalize_image(np.ascontiguousarray(img))[None, ...].astype(np.float32)
        y = np.stack([np.ascontiguousarray(interior), np.ascontiguousarray(rim)], axis=0).astype(np.float32)
        info = {"tile_id": row["tile_id"], "craters_json": row["craters_json"]}
        return torch.from_numpy(x), torch.from_numpy(y), info
