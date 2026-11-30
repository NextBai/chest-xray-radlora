"""Lung masking — toggleable.

Two implementations:
  - lightweight_lung_mask(): Otsu + morphology, CPU, no weights. Fast (~ms/image).
    Chosen for the CLAHE+lung-mask re-extract A/B test against the baseline.
  - maybe_apply_lung_mask(): MedSAM precomputed-mask loader (deferred; needs
    scripts/01_precompute_masks.py + monai/segment-anything + weights).

Bone suppression OFF. Default for the frozen Rad-DINO path is OFF (baseline).
The CLAHE+lightweight variant is an opt-in experiment.

arXiv:2512.23089 confirms lung masking can help multi-label classification;
this lightweight version tests whether that benefit transfers to a FROZEN
Rad-DINO encoder (domain-shift risk on a frozen model trained on raw CXR).
"""
from __future__ import annotations

import cv2
import numpy as np


def lightweight_lung_mask(gray: np.ndarray,
                          min_area_frac: float = 0.01,
                          kernel: int = 15) -> np.ndarray:
    """Otsu + morphology lung mask. Returns uint8 {0,255} same H×W.

    Lungs are the large dark (radiolucent) regions in a frontal CXR. We
    threshold (THRESH_BINARY_INV+OTSU), keep the largest connected components
    (the two lung fields), and close/open to fill vasculature heterogeneity.
    Crude but weight-free and fast — for A/B testing only, not production.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    if num <= 1:
        return np.zeros_like(gray)
    mask = np.zeros_like(gray)
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = min_area_frac * gray.size
    order = np.argsort(areas)[::-1]
    # keep up to the 3 largest components above the area floor (2 lungs ± merged)
    kept = 0
    for i in order:
        if areas[i] < min_area or kept >= 3:
            break
        mask[labels == (i + 1)] = 255
        kept += 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def apply_mask(gray: np.ndarray, mask: np.ndarray, fill: int = 0) -> np.ndarray:
    """Zero out pixels outside the lung mask. mask: H×W {0,255} uint8."""
    return np.where(mask > 0, gray, fill).astype(gray.dtype)


def maybe_apply_lung_mask(gray: np.ndarray, image_name: str,
                          enabled: bool = False, masks_dir=None) -> np.ndarray:
    """MedSAM precomputed-mask path (deferred). Default OFF → unchanged."""
    if not enabled:
        return gray
    from pathlib import Path
    if masks_dir is None:
        raise NotImplementedError("Lung mask enabled but masks_dir unset.")
    mask_path = Path(masks_dir) / (Path(image_name).stem + ".png")
    if not mask_path.exists():
        raise FileNotFoundError(
            f"Mask not found: {mask_path}. Run scripts/01_precompute_masks.py first."
        )
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    return apply_mask(gray, mask)
