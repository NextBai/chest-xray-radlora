"""Clinically-safe augmentation.

FORBIDDEN:
  - vertical flip (creates dextrocardia — non-physiological)
  - large rotations (distorts anatomy)

SAFE:
  - small rotation ±15°
  - gamma, brightness/contrast jitter
  - CLAHE-as-aug

RandAugment is usable at moderate severity but Nature Medicine 2024 warns it
harms fairness — use carefully. We use a hand-picked clinically-safe set.

NOTE: augmentation applies to the from-scratch training path only.
The frozen Rad-DINO extraction path uses NO augmentation (deterministic embeddings).
"""
from __future__ import annotations

import numpy as np
import cv2

# ponytail: DataLoader spawns 8 workers; each imports this module and would
# spawn its own cv2 thread pool → oversubscribing the 24-core CPU on the
# --augment path. Cap cv2 to single-threaded per worker (the ops here are
# tiny per-image warps/LUTs; threads don't help and contend). Set at the cv2
# consumer so it applies in every worker that touches augmentation.
cv2.setNumThreads(0)


def safe_augment(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply clinically-safe augmentations to a grayscale uint8 image."""
    h, w = gray.shape[:2]

    # 1. small rotation ±15° (reflect border to avoid black triangles)
    angle = float(rng.uniform(-15.0, 15.0))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(gray, M, (w, h),
                         flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)

    # 2. gamma jitter (brightness non-linear)
    gamma = float(rng.uniform(0.8, 1.2))
    inv = 1.0 / gamma
    table = (np.arange(256, dtype=np.float32) / 255.0) ** inv * 255.0
    out = cv2.LUT(out, table.astype(np.uint8))

    # 3. brightness offset
    delta = int(rng.integers(-15, 16))
    out = np.clip(out.astype(np.int32) + delta, 0, 255).astype(np.uint8)

    return out
