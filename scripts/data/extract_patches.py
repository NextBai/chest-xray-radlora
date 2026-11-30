"""Precompute Rad-DINO patch-token features (attention-pooling input) for NIH.

Same frozen backbone / preset / guardrails as 02_extract_features.py, but
instead of caching only the CLS token we cache a pooled patch grid
([B, grid*grid, 768]) so an attention-pooling head can exploit local
spatial detail that the single CLS token discards (root cause of weak
Pneumonia/Infiltration/Consolidation per CheXFound-GLoRI / Rad-DINO^AP).

Outputs:
  cache/features/trainval_patches.npz -> patches[N,G*G,768] float16,
                                         labels[N,14] float32, names[N], classes
  cache/features/test_patches.npz     -> same

Usage:
  python scripts/data/extract_patches.py --limit 64   # smoke test
  python scripts/data/extract_patches.py              # both splits, grid=12
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import FEATURES_DIR, EXTRACT_BATCH, NUM_WORKERS, PIN_MEMORY, PREFETCH_FACTOR
from data.labels import (
    load_entries, assign_splits, build_image_index, check_patient_leakage,
)
from data.dataset import NIHFeatureDataset
from models.backbone import RadDinoBackbone

CLASSES_14 = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]


def extract_split(backbone, df, image_index, split, grid, batch_size,
                  num_workers, limit):
    sub = df[df["split"] == split].reset_index(drop=True)
    if limit:
        sub = sub.head(limit)
    ds = NIHFeatureDataset(sub, image_index, clahe=False, lung_mask=False)
    dl = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=PIN_MEMORY, shuffle=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=PREFETCH_FACTOR if num_workers > 0 else None,
    )

    n = len(ds)
    ntok = grid * grid
    patches = np.zeros((n, ntok, 768), dtype=np.float16)
    lab = np.zeros((n, 14), dtype=np.float32)
    names = [None] * n
    pos = 0
    t0 = time.time()

    with torch.no_grad():
        for i, (x, y, nm) in enumerate(dl):
            x = x.to("cuda", non_blocking=True)
            p = backbone.embed_patches(x, grid=grid).cpu().numpy().astype(np.float16)
            b = p.shape[0]
            patches[pos:pos + b] = p
            lab[pos:pos + b] = y.numpy()
            for j, name in enumerate(nm):
                names[pos + j] = name
            pos += b
            if (i + 1) % 50 == 0 or pos == n:
                rate = pos / max(1e-6, time.time() - t0)
                eta = (n - pos) / max(1e-6, rate)
                logger.info(f"  [{split}] {pos}/{n}  {rate:.1f} img/s  ETA {eta/60:.1f} min")

    return {"patches": patches, "labels": lab,
            "names": np.array(names, dtype=object)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["trainval", "test", "both"], default="both")
    ap.add_argument("--grid", type=int, default=12,
                    help="pool patch grid to grid x grid tokens")
    ap.add_argument("--batch", type=int, default=EXTRACT_BATCH)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--limit", type=int, default=None, help="smoke test cap")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Grid={args.grid} -> {args.grid*args.grid} tokens/image")
    logger.info("Loading labels & building image index...")
    df = assign_splits(load_entries())
    logger.info(f"  total rows: {len(df)}")
    leak = check_patient_leakage(df)
    logger.info(f"  patient leakage check: {leak}")
    image_index = build_image_index()
    logger.info(f"  indexed images: {len(image_index)}")

    logger.info("Loading Rad-DINO (frozen, bf16, SDPA, channels_last)...")
    backbone = RadDinoBackbone().to("cuda")
    backbone.eval()

    splits = ["trainval", "test"] if args.split == "both" else [args.split]
    for split in splits:
        n_split = (df["split"] == split).sum()
        logger.info(f"\n=== Extracting {split} patches ({n_split} images) ===")
        out = extract_split(backbone, df, image_index, split, args.grid,
                            args.batch, args.workers, args.limit)
        parts = [split, "patches", f"g{args.grid}"]
        if args.limit:
            parts.append(str(args.limit))
        out_path = FEATURES_DIR / f"{'_'.join(parts)}.npz"
        np.savez(out_path,
                 patches=out["patches"],
                 labels=out["labels"],
                 names=out["names"],
                 classes=np.array(CLASSES_14),
                 config=np.array({"grid": args.grid, "ntok": args.grid * args.grid}))
        logger.info(f"  saved: {out_path}  patches={out['patches'].shape} "
              f"labels={out['labels'].shape}")

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
