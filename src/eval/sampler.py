"""Class-balanced sampler for multi-label embeddings.

NIH ChestX-ray14 is heavily imbalanced (No Finding dominant; Hernia n=141 in
trainval). A weighted sampler oversamples rare-positive images so each
mini-batch sees rare classes more often. Weights derived from per-class
positive counts via effective-number-of-samples (Cui et al., CVPR 2019).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Sampler


def effective_weights(labels: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Per-class effective-number weight, then per-image weight = max over its
    positive classes. labels: [N, C] multi-hot."""
    pos = labels.sum(axis=0).astype(np.float64)          # [C]
    pos = np.maximum(pos, 1.0)
    eff = (1.0 - beta) / (1.0 - beta ** pos)              # [C]
    # image weight = max effective weight among its positives (No-Finding rows -> min)
    img_w = np.where(labels > 0, eff[None, :], 0.0).max(axis=1)
    img_w = np.where(img_w > 0, img_w, eff.min())         # No-Finding rows get smallest
    return img_w / img_w.sum()


class WeightedSampler(Sampler):
    """Replacement sampler drawing indices ~ image weights."""

    def __init__(self, weights: np.ndarray, num_samples: int, seed: int = 42):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = num_samples
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        idx = torch.multinomial(self.weights, self.num_samples, replacement=True,
                                generator=self.generator)
        return iter(idx.tolist())

    def __len__(self) -> int:
        return self.num_samples
