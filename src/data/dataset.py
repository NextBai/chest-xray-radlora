"""Dataset / DataLoader for NIH ChestX-ray14.

Feature-extraction dataset returns preprocessed CHW tensors (Rad-DINO preset)
+ multi-hot labels + image names. No augmentation (deterministic embeddings).

DataLoader config: pin_memory=True, num_workers=8, persistent_workers for
re-use. Images are resized on load — raw arrays are never held in memory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NUM_CLASSES, SEED, SCRATCH_DIR, LORA_CACHE_DIR, DINOV3_CACHE_DIR
from data.labels import multihot
from data.preprocess import (prepare_for_rad_dino, load_scratch_image,
                             prepare_scratch_runtime, load_lora_cached,
                             prepare_lora_runtime, prepare_for_dinov3,
                             load_dinov3_cached, prepare_dinov3_runtime)


class NIHFeatureDataset(Dataset):
    """Returns (tensor CHW float32 3×518×518, multihot float32[14], image_name)."""

    def __init__(self, df: pd.DataFrame, image_index: dict[str, str],
                 clahe: bool = False, lung_mask: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_index = image_index
        self.clahe = clahe
        self.lung_mask = lung_mask

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        name = row["image"]
        path = self.image_index.get(name)
        if path is None:
            raise KeyError(f"Image not in index: {name}")
        arr = prepare_for_rad_dino(path, clahe=self.clahe, lung_mask=self.lung_mask)
        x = torch.from_numpy(arr)
        y = torch.from_numpy(multihot(row["labels"]))
        return x, y, name


def make_loader(ds: Dataset, batch_size: int, num_workers: int,
                shuffle: bool, pin_memory: bool = True):
    from torch.utils.data import DataLoader
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=shuffle,
        persistent_workers=(num_workers > 0),
    )


class NIHScratchDataset(Dataset):
    """From-scratch path dataset (user-approved 2026-06-29, plan A).

    Reads OFFLINE CLAHE+pad uint8 intermediates from {scratch_dir}/{split}/,
    then applies runtime augment → resize(size) → per-image z-score → CHW.

    The offline pass (scripts/08_preprocess_scratch.py) must have run first and
    written {stem}.png for every image in `df`. `split` selects the subdir.

    Augmentation uses a per-worker RNG (seeded from SEED + worker id) so
    multi-worker DataLoader runs are reproducible and independent.
    """

    def __init__(self, df: pd.DataFrame, split: str, size: int = 224,
                 augment: bool = False, scratch_dir: Path = SCRATCH_DIR,
                 seed: int = SEED):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.df = df.reset_index(drop=True)
        self.split = split
        self.size = size
        self.augment = augment
        self.scratch_dir = Path(scratch_dir)
        self.seed = seed
        self._rng: np.random.Generator | None = None  # lazy per-worker init

    def _get_rng(self) -> np.random.Generator:
        """Per-worker RNG seeded from base seed + worker id (or index fallback)."""
        if self._rng is None:
            try:
                info = torch.utils.data.get_worker_info()
                wid = info.id if info is not None else 0
            except Exception:
                wid = 0
            self._rng = np.random.default_rng(self.seed + wid)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        name = row["image"]
        gray = load_scratch_image(name, self.split, self.scratch_dir)
        x = prepare_scratch_runtime(
            gray, size=self.size, augment=self.augment, rng=self._get_rng()
        )
        x = torch.from_numpy(x)
        y = torch.from_numpy(multihot(row["labels"]))
        return x, y, name


class NIHLoraCachedDataset(Dataset):
    """LoRA-path dataset on OFFLINE 518x518 uint8 intermediates (2026-06-29).

    Reads the precomputed 518x518 uint8 cache (scripts/11_preprocess_lora_cache)
    and applies the runtime CXR normalization only — no PNG decode, no resize
    (the expensive stages are done once offline). Bit-exact identical to
    NIHFeatureDataset/prepare_for_rad_dino, just CPU-cheap. No augmentation on
    the LoRA path, so caching is safe and deterministic.

    The offline pass must have written {stem}.png for every image in `df`,
    under {lora_cache_dir}/{split}/.
    """

    def __init__(self, df: pd.DataFrame, split: str,
                 lora_cache_dir: Path = LORA_CACHE_DIR,
                 targets: np.ndarray | None = None,
                 augment: bool = False, seed: int = SEED):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.df = df.reset_index(drop=True)
        self.split = split
        self.lora_cache_dir = Path(lora_cache_dir)
        # Optional corrected multi-hot targets [N,14] (Rank 2 teacher correction).
        # If given, replaces row["labels"] for label noise learning; indexed by
        # row position after reset_index. None = read original NLP labels (default).
        self.targets = targets
        # Runtime augmentation (train only). val/test stay augment=False so their
        # embeddings stay bit-exact to the frozen baseline. Uses a per-worker RNG
        # (seeded from SEED + worker id) so multi-worker runs are reproducible.
        self.augment = augment
        self.seed = seed
        self._rng: np.random.Generator | None = None  # lazy per-worker init

    def _get_rng(self) -> np.random.Generator:
        """Per-worker RNG seeded from base seed + worker id (or index fallback)."""
        if self._rng is None:
            try:
                info = torch.utils.data.get_worker_info()
                wid = info.id if info is not None else 0
            except Exception:
                wid = 0
            self._rng = np.random.default_rng(self.seed + wid)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        name = row["image"]
        gray = load_lora_cached(name, self.split, self.lora_cache_dir)
        x = prepare_lora_runtime(gray, augment=self.augment, rng=self._get_rng())
        x = torch.from_numpy(x)
        y = torch.from_numpy(self.targets[i]) if self.targets is not None \
            else torch.from_numpy(multihot(row["labels"]))
        return x, y, name


class NIHDinoV3FeatureDataset(Dataset):
    """DINOv3 frozen-extraction dataset (階段 A — 2026-06-30).

    Returns preprocessed CHW float32 3×512×512 (ImageNet norm) + multi-hot
    labels + image name, reading directly from the raw NIH PNGs via
    prepare_for_dinov3. Used by scripts/12_dinov3_extract.py for one-shot
    embedding/patch extraction (deterministic — no augmentation, no cache
    needed since extraction runs once, unlike the multi-epoch LoRA path).

    Mirrors NIHFeatureDataset's contract but swaps the Rad-DINO 518/CXR-norm
    preset for the DINOv3 512/ImageNet-norm preset. Coexists with the Rad-DINO
    datasets; does not modify them.
    """

    def __init__(self, df: pd.DataFrame, image_index: dict[str, str],
                 clahe: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_index = image_index
        self.clahe = clahe

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        name = row["image"]
        path = self.image_index.get(name)
        if path is None:
            raise KeyError(f"Image not in index: {name}")
        arr = prepare_for_dinov3(path, clahe=self.clahe)
        x = torch.from_numpy(arr)
        y = torch.from_numpy(multihot(row["labels"]))
        return x, y, name


class NIHDinoV3CachedDataset(Dataset):
    """DINOv3 dataset on OFFLINE 512x512 uint8 intermediates.

    Reads the precomputed 512x512 uint8 cache (scripts/14_preprocess_dinov3_cache)
    and applies runtime ImageNet normalization only — no PNG decode, no resize.
    Bit-exact identical to NIHDinoV3FeatureDataset/prepare_for_dinov3, just
    CPU-cheap. Reserved for a future DINOv3 LoRA path (階段 C) that runs the
    backbone forward+backward per batch for multiple epochs; 階段 A extraction
    uses NIHDinoV3FeatureDataset (from raw) instead.
    """

    def __init__(self, df: pd.DataFrame, split: str,
                 cache_dir: Path = DINOV3_CACHE_DIR):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.df = df.reset_index(drop=True)
        self.split = split
        self.cache_dir = Path(cache_dir)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        name = row["image"]
        gray = load_dinov3_cached(name, self.split, self.cache_dir)
        x = prepare_dinov3_runtime(gray)
        x = torch.from_numpy(x)
        y = torch.from_numpy(multihot(row["labels"]))
        return x, y, name
