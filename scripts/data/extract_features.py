"""Precompute Rad-DINO 768-d embeddings for the NIH ChestX-ray14 splits.

RTX 5090 Blackwell sm_120 guardrails:
  - bf16 autocast, SDPA attention (no FA4), channels_last
  - single-card, NO DDP
  - torch.set_float32_matmul_precision("high")

Outputs (one per official split):
  cache/features/trainval.npz  -> embeddings[N,768] float16, labels[N,14] float32, names[N]
  cache/features/test.npz      -> same

Usage:
  python scripts/data/extract_features.py            # both splits
  python scripts/data/extract_features.py --split test
  python scripts/data/extract_features.py --limit 64 # smoke test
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

from config import (
    FEATURES_DIR, EXTRACT_BATCH, NUM_WORKERS, PIN_MEMORY, PREFETCH_FACTOR,
    EMBED_DIM, USE_CLAHE,
)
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


def extract_split(backbone, df, image_index, split, batch_size, num_workers,
                  limit, clahe, lung_mask):
    sub = df[df["split"] == split].reset_index(drop=True)
    if limit:
        sub = sub.head(limit)
    ds = NIHFeatureDataset(sub, image_index, clahe=clahe, lung_mask=lung_mask)
    dl = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        pin_memory=PIN_MEMORY, shuffle=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=PREFETCH_FACTOR if num_workers > 0 else None,
    )

    n = len(ds)
    emb = np.zeros((n, EMBED_DIM), dtype=np.float16)
    lab = np.zeros((n, 14), dtype=np.float32)
    names = [None] * n
    pos = 0
    t0 = time.time()

    with torch.no_grad():
        for i, (x, y, nm) in enumerate(dl):
            x = x.to("cuda", non_blocking=True)
            e = backbone.embed(x).cpu().numpy().astype(np.float16)
            b = e.shape[0]
            emb[pos:pos + b] = e
            lab[pos:pos + b] = y.numpy()
            for j, name in enumerate(nm):
                names[pos + j] = name
            pos += b
            if (i + 1) % 50 == 0 or pos == n:
                rate = pos / max(1e-6, time.time() - t0)
                eta = (n - pos) / max(1e-6, rate)
                logger.info(f"  [{split}] {pos}/{n}  {rate:.1f} img/s  ETA {eta/60:.1f} min")

    return {"embeddings": emb, "labels": lab, "names": np.array(names, dtype=object)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["trainval", "test", "both"], default="both")
    ap.add_argument("--batch", type=int, default=EXTRACT_BATCH)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--limit", type=int, default=None, help="smoke test cap")
    ap.add_argument("--clahe", action="store_true", help="enable CLAHE")
    ap.add_argument("--lung-mask", action="store_true",
                    help="enable lightweight Otsu lung mask")
    ap.add_argument("--tag", default="", help="output filename suffix (e.g. _clahe_lung)")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    cfg_tag = []
    if args.clahe:
        cfg_tag.append("CLAHE")
    if args.lung_mask:
        cfg_tag.append("LungMask")
    cfg_str = f"[{'+'.join(cfg_tag) if cfg_tag else 'baseline'}]"
    logger.info(f"Config {cfg_str}  tag='{args.tag}'")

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
    logger.info(f"  embed_dim={backbone.embed_dim}")

    splits = ["trainval", "test"] if args.split == "both" else [args.split]
    for split in splits:
        n_split = (df["split"] == split).sum()
        logger.info(f"\n=== Extracting {split} ({n_split} images) {cfg_str} ===")
        out = extract_split(backbone, df, image_index, split,
                            args.batch, args.workers, args.limit,
                            args.clahe, args.lung_mask)
        parts = [split]
        if args.tag:
            parts.append(args.tag)
        elif args.limit:
            parts.append(str(args.limit))
        out_path = FEATURES_DIR / f"{'_'.join(parts)}.npz"
        np.savez(out_path,
                 embeddings=out["embeddings"],
                 labels=out["labels"],
                 names=out["names"],
                 classes=np.array(CLASSES_14),
                 config=np.array({"clahe": args.clahe, "lung_mask": args.lung_mask}))
        logger.info(f"  saved: {out_path}  emb={out['embeddings'].shape} "
              f"labels={out['labels'].shape}")

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
