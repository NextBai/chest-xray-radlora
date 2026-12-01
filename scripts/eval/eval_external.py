"""External pack inference — stratified SEEN vs HELD-OUT evaluation.

Loads the LoRA best.pt (Rad-DINO all-linear+cosine, NIH test 0.8433) and
scores the CXR_Test_Pack. The pack is an NIH14 resample, NOT an independent
external set — verified 5606/5606 filenames exist in Data_Entry_2017.csv.
Stratification by our actual LoRA split:

  SEEN     = pack images in our train ∪ val (model/selection saw them) → leakage
  HELD-OUT = pack images in our test (held out, but already scored in 0.8433)

Reports per-class + mean AUROC for ALL / SEEN / HELD-OUT. The
SEEN−HELD-OUT gap is a training-memory diagnostic. HELD-OUT should track
0.8433 (it is a subset of the 25596 test set).

sm_120 guardrails: bf16 autocast, inference_mode, single-card, no DDP.

Usage:
  python scripts/eval/eval_external.py --limit 32    # smoke
  python scripts/eval/eval_external.py               # full 5606
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import (CKPT_DIR, RESULTS_DIR, EMBED_DIM, NUM_CLASSES, CLASSES_14, SEED)
from data.labels import (load_entries, assign_splits,
                         patient_disjoint_train_val, multihot)
from data.preprocess import prepare_for_rad_dino
from models.backbone import RadDinoLoRA
from models.head import AttentionPoolProbe
from eval.probe import per_class_auc

DEVICE = "cuda"
GRID = 12
DEFAULT_TAG = "r16_all_cosine"
# 測試包屬 NIH 衍生資料、不入倉：以 CXR_PACK_DIR 或 --pack_dir 指定（無任何本機絕對路徑預設值）
PACK_DEFAULT = Path(os.environ.get("CXR_PACK_DIR", "CXR_Test_Pack"))
RAD_DINO_LORA_BEST = 0.8433  # NIH 25596-test mean AUROC, for HELD-OUT ref


class PackDataset(Dataset):
    """Yield (CHW float32 image, 14-d multi-hot, name) from the pack."""

    def __init__(self, rows, img_dir: Path):
        self.rows = rows  # list[(name, labels_str)]
        self.img_dir = img_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, labels_str = self.rows[i]
        x = prepare_for_rad_dino(self.img_dir / name, clahe=False, lung_mask=False)
        y = multihot(labels_str)
        return torch.from_numpy(x), torch.from_numpy(y), name


def load_pack(pack_dir: Path):
    csv_path = pack_dir / "sample_labels.csv"
    img_dir = pack_dir / "sample" / "images"
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["Image Index"], r["Finding Labels"]))
    return rows, img_dir


def stratify_seen(pack_names, tr_set, va_set) -> np.ndarray:
    """True = SEEN (in our train or val). False = HELD-OUT (our test)."""
    return np.array([n in tr_set or n in va_set for n in pack_names], dtype=bool)


@torch.inference_mode()
def score(backbone, head, ds, batch=32, workers=0) -> np.ndarray:
    backbone.eval()
    head.eval()
    dl = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False,
                    pin_memory=True, persistent_workers=(workers > 0))
    out = []
    for x, _, _ in dl:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            feats = backbone(x)
            logits = head(feats.float())
        out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def report_block(y: np.ndarray, probs: np.ndarray) -> dict:
    per, mean = per_class_auc(y, probs)
    per_d = {CLASSES_14[c]: (None if np.isnan(per[c]) else float(per[c]))
             for c in range(len(CLASSES_14))}
    return {"mean": float(mean), "per_class": per_d}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG,
                    help="checkpoint tag under cache/ckpt/")
    ap.add_argument("--pack_dir", default=str(PACK_DEFAULT))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="smoke cap")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")

    # 1. load pack rows
    rows, img_dir = load_pack(Path(args.pack_dir))
    if args.limit:
        rows = rows[:args.limit]
    pack_names = [r[0] for r in rows]
    logger.info(f"pack: {len(rows)} imgs  dir={img_dir}")

    # 2. rebuild our LoRA split → stratify pack into SEEN / HELD-OUT
    df = assign_splits(load_entries())
    tr_df, va_df = patient_disjoint_train_val(df)
    te_df = df[df["split"] == "test"]
    tr_set, va_set = set(tr_df["image"]), set(va_df["image"])
    seen_mask = stratify_seen(pack_names, tr_set, va_set)
    n_seen = int(seen_mask.sum())
    n_held = int((~seen_mask).sum())
    n_leak_te = sum(1 for n in pack_names if n in set(te_df["image"]))
    logger.info(f"  SEEN(train+val)={n_seen}  HELD-OUT(test)={n_held}  "
          f"(pack∩our test={n_leak_te})")

    # 3. build model + load best.pt
    ckpt = CKPT_DIR / args.tag / "best.pt"
    if not ckpt.exists():
        sys.exit(f"ERROR: checkpoint not found: {ckpt}")
    logger.info(f"loading {ckpt}")
    backbone = RadDinoLoRA(grid=GRID, lora_r=16, lora_alpha=16,
                           target_modules="all", grad_ckpt=False).to(DEVICE)
    head = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                              hidden=512, dropout=0.4).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    backbone.net.load_state_dict(ck["lora_sd"], strict=False)  # base already loaded
    head.load_state_dict(ck["head_sd"])
    logger.info(f"  restored LoRA adapters + head  "
          f"(trainable={backbone.trainable_params()} params)")

    # 4. inference
    ds = PackDataset(rows, img_dir)
    logger.info(f"running inference (bs={args.batch}, workers={args.workers})...")
    probs = score(backbone, head, ds, batch=args.batch, workers=args.workers)
    y = np.stack([multihot(r[1]) for r in rows])
    logger.info(f"  probs {probs.shape}  y {y.shape}  {time.time()-t0:.0f}s")

    # 5. stratified report
    all_r = report_block(y, probs)
    seen_r = report_block(y[seen_mask], probs[seen_mask])
    held_r = report_block(y[~seen_mask], probs[~seen_mask])

    out = {
        "model": "rad-dino-lora-all-linear-cosine",
        "checkpoint": str(ckpt),
        "pack_dir": str(Path(args.pack_dir)),
        "pack_n": len(rows), "seen_n": n_seen, "held_n": n_held,
        "baseline_nih_test_auc_25596": RAD_DINO_LORA_BEST,
        "all": all_r,
        "seen": seen_r,
        "held": held_r,
        "seen_minus_held_gap": round(seen_r["mean"] - held_r["mean"], 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = RESULTS_DIR / "eval_external_pack.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    logger.info("\n=== External pack (stratified) vs NIH test 0.8433 ===")
    logger.info(f"  ALL  {len(rows):5d}  mean {all_r['mean']:.4f}")
    logger.info(f"  SEEN {n_seen:5d}  mean {seen_r['mean']:.4f}  "
          f"(train+val — LEAKAGE)")
    logger.info(f"  HELD {n_held:5d}  mean {held_r['mean']:.4f}  "
          f"(test subset — vs 0.8433)")
    logger.info(f"  SEEN-HELD gap {seen_r['mean']-held_r['mean']:+.4f}  "
          f"(training-memory diagnostic)")
    logger.info(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
