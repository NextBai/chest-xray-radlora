"""Preprocessing & normalization.

Two paths:
  - prepare_for_rad_dino(): FROZEN Rad-DINO feature extraction.
    Uses the model's BitImageProcessor preset (rescale 1/255, resize 518,
    CXR mean/std 0.5307/0.2583). CLAHE is an opt-in toggle (OFF by default —
    a frozen encoder trained on raw CXR would see CLAHE as domain shift).
  - prepare_scratch_offline() / prepare_scratch_runtime(): from-scratch path
    (user-approved 2026-06-29, plan A). Offline CLAHE + aspect-pad uint8 PNG
    intermediates (512×512); runtime safe_augment + resize + per-image
    z-score. Consumed by NIHScratchDataset.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (RAD_DINO_INPUT, RAD_DINO_MEAN, RAD_DINO_STD,
                    SCRATCH_DIR, LORA_CACHE_DIR,
                    DINOv3_INPUT, DINOv3_MEAN, DINOv3_STD, DINOV3_CACHE_DIR)

# Intermediate-prod size for the from-scratch path (user-approved 2026-06-29).
# Stored as CLAHE + aspect-pad uint8 PNG; z-score + augment stay runtime so the
# same cache serves any downstream input size (224/256/384) without recompute.
SCRATCH_INTERMEDIATE_SIZE = 512


def validate_image(path: str | Path) -> bool:
    """Verify a PNG is readable (skip corrupted files → prevents DataLoader crash)."""
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False


def load_gray(path: str | Path) -> np.ndarray:
    """Load PNG as grayscale uint8 H×W. NIH PNGs are 1024×1024 mode L."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    """Replicate grayscale to 3 channels (Rad-DINO expects 3-channel input)."""
    return np.stack([gray, gray, gray], axis=-1)


def apply_clahe(gray: np.ndarray, clip: float = 2.0,
                tile: tuple[int, int] = (8, 8)) -> np.ndarray:
    """CLAHE enhances lung texture. ONLY for classification input —
    CLAHE harms segmentation (Left Lung IoU 0.848→0.752), so never feed
    CLAHE to the segmentation model."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    return clahe.apply(gray)


def aspect_resize_pad(gray: np.ndarray, size: int = RAD_DINO_INPUT) -> np.ndarray:
    """Aspect-ratio-preserving resize + center pad to size×size.

    Preserves the full lung field (no center crop). NIH images are ~square
    (1024×1024), so pad/crop coincide, but this is robust to non-square inputs.
    """
    h, w = gray.shape[:2]
    scale = size / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=gray.dtype)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def per_image_zscore(arr: np.ndarray) -> np.ndarray:
    """Per-image z-score (NOT dataset-wide ImageNet stats).

    This dataset's mean/std varies wildly image-to-image (125–180 / 48–72),
    so per-image normalization is correct for from-scratch training. OFF for
    the frozen Rad-DINO path (use preset CXR norm instead).
    """
    m = arr.mean()
    s = arr.std() + 1e-6
    return (arr - m) / s


def prepare_for_rad_dino(path: str | Path, clahe: bool = False,
                         lung_mask: bool = False) -> np.ndarray:
    """FROZEN Rad-DINO input pipeline → CHW float32, 3×518×518.

    Stages: load → [lightweight lung mask opt-in] → [CLAHE opt-in]
            → [apply mask] → aspect-pad to 518 → rescale 1/255 → CXR norm.
    Returns CHW float32 (ready for torch.from_numpy).

    clahe/lung_mask default OFF (baseline). The CLAHE+lung-mask variant is an
    A/B experiment — see lung_mask.lightweight_lung_mask.
    """
    gray = load_gray(path)
    if lung_mask:
        from data.lung_mask import lightweight_lung_mask, apply_mask
        mask = lightweight_lung_mask(gray)
        if clahe:
            gray = apply_clahe(gray)
        gray = apply_mask(gray, mask)  # zero background after CLAHE
    elif clahe:
        gray = apply_clahe(gray)
    gray = aspect_resize_pad(gray, RAD_DINO_INPUT)
    rgb = _to_rgb(gray).astype(np.float32) / 255.0
    rgb = (rgb - np.array(RAD_DINO_MEAN, dtype=np.float32)) / np.array(RAD_DINO_STD, dtype=np.float32)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)  # CHW


# ─────────────────────────────────────────────────────────────────────────
# From-scratch path (user-approved 2026-06-29, plan A)
#
# Two-stage design: an OFFLINE one-shot pass produces CLAHE + aspect-pad
# uint8 PNG intermediates (so CLAHE never recomputes per epoch); the RUNTIME
# pass loads an intermediate, applies clinically-safe augmentation on the
# uint8, resizes to the backbone's input, then per-image z-scores. z-score
# stays runtime because it is a stateless affine map — caching it would
# double disk for zero compute savings and break gamma/LUT augmentation.
# ─────────────────────────────────────────────────────────────────────────

def prepare_scratch_offline(path: str | Path, clahe: bool = True,
                            size: int = SCRATCH_INTERMEDIATE_SIZE) -> np.ndarray:
    """OFFLINE from-scratch stage → uint8 H×W (to save as lossless PNG).

    Stages: validate → load_gray → [CLAHE] → aspect_resize_pad(size).
    No normalization (z-score is runtime). Returns uint8 so the caller can
    write a lossless PNG; reload is bit-exact.
    """
    if not validate_image(path):
        raise ValueError(f"Corrupted or unreadable image: {path}")
    gray = load_gray(path)
    if clahe:
        gray = apply_clahe(gray)
    return aspect_resize_pad(gray, size)


def load_scratch_image(name: str, split: str,
                       scratch_dir: Path = SCRATCH_DIR) -> np.ndarray:
    """Load an offline intermediate (CLAHE + pad uint8) → H×W uint8.

    Layout: {scratch_dir}/{split}/{stem}.png. split ∈ {'train','val','test'}.
    """
    path = Path(scratch_dir) / split / f"{Path(name).stem}.png"
    return load_gray(path)


def prepare_scratch_runtime(gray: np.ndarray, size: int = 224,
                            augment: bool = False,
                            rng: np.random.Generator | None = None) -> np.ndarray:
    """RUNTIME from-scratch stage → CHW float32 3×size×size.

    Stages: [safe_augment on uint8, train only] → resize(size) → /255
            → per-image z-score → CHW. Augmentation runs on uint8 (matches
            safe_augment's contract; gamma/LUT need uint8 range). Resize is a
    plain cv2.resize — the offline stage already aspect-padded to a square,
    so no re-pad is needed.
    """
    if augment:
        from data.augment import safe_augment
        if rng is None:
            rng = np.random.default_rng()
        gray = safe_augment(gray, rng)
    if gray.shape[0] != size or gray.shape[1] != size:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    rgb = _to_rgb(gray).astype(np.float32) / 255.0
    rgb = per_image_zscore(rgb)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────
# LoRA-path offline cache (user-approved 2026-06-29)
#
# The LoRA training path runs Rad-DINO forward+backward per batch (gradients
# must flow), so embeddings can't be cached. The CPU bottleneck on the full
# 78k set is PNG decode (1024x1024) + aspect-resize to 518 — repeated every
# epoch. This two-stage split precomputes the 518x518 uint8 result ONCE
# (bit-exact to prepare_for_rad_dino's first two stages); runtime then only
# does load + /255 + CXR norm (cheap). No augmentation on the LoRA path, so
# caching is safe. Same pattern as the from-scratch 512x512 cache above.
# ─────────────────────────────────────────────────────────────────────────

def prepare_lora_cache_offline(path: str | Path,
                               size: int = RAD_DINO_INPUT) -> np.ndarray:
    """OFFLINE LoRA-cache stage -> uint8 H x W (to save as lossless PNG).

    Stages: validate -> load_gray -> aspect_resize_pad(518). No normalization
    (CXR norm is runtime). Returns uint8 so the caller writes a lossless PNG;
    reload is bit-exact. Identical to the first two stages of
    prepare_for_rad_dino, so cached inputs match the frozen-path preset.
    """
    if not validate_image(path):
        raise ValueError(f"Corrupted or unreadable image: {path}")
    gray = load_gray(path)
    return aspect_resize_pad(gray, size)


def load_lora_cached(name: str, split: str,
                     cache_dir: Path = LORA_CACHE_DIR) -> np.ndarray:
    """Load an offline LoRA-cache intermediate (518x518 uint8) -> H x W uint8.

    Layout: {cache_dir}/{split}/{stem}.png. split in {'train','val','test'}.
    """
    path = Path(cache_dir) / split / f"{Path(name).stem}.png"
    return load_gray(path)


def prepare_lora_runtime(gray: np.ndarray,
                         augment: bool = False,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """RUNTIME LoRA-cache stage -> CHW float32 3x518x518.

    Stages: [safe_augment on uint8, train only] -> to_rgb -> /255 -> CXR mean/std
    norm -> CHW. Identical to the last two stages of prepare_for_rad_dino, so
    cached + runtime (augment=False) == preset exactly. Augmentation runs on
    uint8 (matches safe_augment's contract; gamma/LUT need uint8 range), BEFORE
    the CXR norm — so val/test (augment=False) stay bit-exact to the frozen
    baseline and only the train split sees augmented samples. No resize (the
    offline stage already aspect-padded to 518x518).
    """
    if augment:
        from data.augment import safe_augment
        if rng is None:
            rng = np.random.default_rng()
        gray = safe_augment(gray, rng)
    rgb = _to_rgb(gray).astype(np.float32) / 255.0
    rgb = (rgb - np.array(RAD_DINO_MEAN, dtype=np.float32)) / np.array(RAD_DINO_STD, dtype=np.float32)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────
# DINOv3-path offline cache (階段 A — 2026-06-30)
#
# DINOv3 ViT-L/16 (patch=16) requires input dims to be multiples of 16; the
# Rad-DINO preset's 518 is NOT a multiple of 16, so the DINOv3 path needs its
# own 512x512 uint8 intermediates. Same two-stage split as the LoRA cache
# (offline aspect-pad uint8 PNG; runtime load + ImageNet norm). DINOv3 is
# web-image SSL (LVD-1689M), so normalization uses ImageNet stats, NOT the CXR
# stats the frozen Rad-DINO preset uses — feeding CXR stats to a model
# pretrained on natural images would be a domain shift on a frozen encoder.
# ─────────────────────────────────────────────────────────────────────────

def prepare_dinov3_cache_offline(path: str | Path,
                                 size: int = DINOv3_INPUT) -> np.ndarray:
    """OFFLINE DINOv3-cache stage -> uint8 H x W (to save as lossless PNG).

    Stages: validate -> load_gray -> aspect_resize_pad(512). No normalization
    (ImageNet norm is runtime). Returns uint8 so the caller writes a lossless
    PNG; reload is bit-exact. Identical in structure to prepare_lora_cache_offline
    but targets 512 (a multiple of DINOv3's patch size 16) instead of 518.
    """
    if not validate_image(path):
        raise ValueError(f"Corrupted or unreadable image: {path}")
    gray = load_gray(path)
    return aspect_resize_pad(gray, size)


def load_dinov3_cached(name: str, split: str,
                       cache_dir: Path = DINOV3_CACHE_DIR) -> np.ndarray:
    """Load an offline DINOv3-cache intermediate (512x512 uint8) -> H x W uint8.

    Layout: {cache_dir}/{split}/{stem}.png. split in {'train','val','test'}.
    """
    path = Path(cache_dir) / split / f"{Path(name).stem}.png"
    return load_gray(path)


def prepare_dinov3_runtime(gray: np.ndarray) -> np.ndarray:
    """RUNTIME DINOv3-cache stage -> CHW float32 3x512x512.

    Stages: to_rgb -> /255 -> ImageNet mean/std norm -> CHW. No resize (the
    offline stage already aspect-padded to 512x512). ImageNet stats because
    DINOv3 was pretrained on web natural images, not CXR.
    """
    rgb = _to_rgb(gray).astype(np.float32) / 255.0
    rgb = (rgb - np.array(DINOv3_MEAN, dtype=np.float32)) / np.array(DINOv3_STD, dtype=np.float32)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


def prepare_for_dinov3(path: str | Path, clahe: bool = False) -> np.ndarray:
    """FROZEN DINOv3 input pipeline -> CHW float32, 3x512x512.

    Stages: load_gray -> [CLAHE opt-in] -> aspect-pad to 512 -> rescale 1/255
            -> ImageNet norm. CLAHE defaults OFF (a frozen encoder pretrained
            on raw web images would see CLAHE as domain shift; the frozen
            Rad-DINO A/B already showed CLAHE degrades a frozen DINOv2-SSL
            encoder, and DINOv3 is the same SSL family).
    """
    gray = load_gray(path)
    if clahe:
        gray = apply_clahe(gray)
    gray = aspect_resize_pad(gray, DINOv3_INPUT)
    rgb = _to_rgb(gray).astype(np.float32) / 255.0
    rgb = (rgb - np.array(DINOv3_MEAN, dtype=np.float32)) / np.array(DINOv3_STD, dtype=np.float32)
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)  # CHW
