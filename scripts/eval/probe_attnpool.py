"""Attention-pooling probe over cached Rad-DINO patch tokens (plan B).

Same patient-disjoint split / seed / focal loss as 04_probe_mlp.py, but
feeds pooled patch tokens [N,144,768] to AttentionPoolProbe instead of the
single CLS token to an MLP. Tests whether recovering patch-level locality
lifts the weak classes (Pneumonia / Infiltration / Consolidation) above the
MLP baseline (TEST mean AUROC 0.8024).

Requires: cache/features/{trainval,test}_patches.npz from 05_extract_patches.py.

Outputs cache/attnpool_compare.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import RESULTS_DIR, FEATURES_DIR, EMBED_DIM, NUM_CLASSES, LR, EPOCHS, FOCAL_GAMMA, SEED
from eval.data import name_to_pid, split_train_val_indices
from eval.probe import per_class_auc
from models.head import AttentionPoolProbe, focal_loss

DEVICE = "cuda"
BATCH = 512


def load_patches(split: str, grid: int = 12, mmap: bool = False) -> dict:
    p = FEATURES_DIR / f"{split}_patches_g{grid}.npz"
    mode = "r" if mmap else None
    d = np.load(p, allow_pickle=True, mmap_mode=mode)
    return {"patches": d["patches"], "labels": d["labels"],
            "names": d["names"], "classes": list(d["classes"])}


def _score(model, X, idx=None, batch=BATCH):
    """Score rows of X (numpy memmap or ndarray). If idx given, score X[idx]."""
    model.eval()
    out = []
    n = len(X) if idx is None else len(idx)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n, batch):
            j = i + batch
            if idx is None:
                chunk = X[i:j]
            else:
                chunk = X[idx[i:j]]
            xb = torch.from_numpy(np.ascontiguousarray(chunk)).to(DEVICE, non_blocking=True).float()
            out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out, axis=0)


class _IndexDataset(torch.utils.data.Dataset):
    """Yield (patch_chunk, label) by row index from a (memmap) numpy array."""

    def __init__(self, X, y, idx):
        self.X = X
        self.y = y
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        return self.X[r], self.y[r]


def run_attnpool(X_tr, y_tr, X_va, y_va, X_te, y_te,
                 tr_idx=None, va_idx=None,
                 epochs: int = EPOCHS, batch_size: int = BATCH,
                 num_workers: int = 0) -> dict:
    torch.manual_seed(SEED)
    model = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                               hidden=512, dropout=0.4).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # If indices are given, X_tr is the full memmap and we slice by idx per
    # batch (avoids copying the whole array into RAM). Otherwise X_tr is
    # already the sliced subset (small grid=12 path).
    if tr_idx is not None:
        ds = _IndexDataset(X_tr, y_tr, tr_idx)
    else:
        ds = _IndexDataset(X_tr, y_tr, np.arange(len(X_tr)))

    # Validation labels aligned to the rows _score(idx=va_idx) will return.
    y_va_eval = y_va[va_idx] if va_idx is not None else y_va

    best = {"auc": -1.0, "state": None, "ep": -1}
    for ep in range(epochs):
        model.train()
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, drop_last=False)
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True).float()
            yb = yb.to(DEVICE, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = focal_loss(logits, yb, gamma=FOCAL_GAMMA)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _, mean = per_class_auc(y_va_eval, _score(model, X_va, idx=va_idx))
        if mean > best["auc"]:
            best = {"auc": mean, "ep": ep,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        logger.info(f"    ep{ep}  val {mean:.4f}  (best {best['auc']:.4f})")
    model.load_state_dict(best["state"])
    per, mean = per_class_auc(y_te, _score(model, X_te))
    return {"config": "attn_pool", "val_mean_auc": best["auc"],
            "best_epoch": best["ep"], "test_mean_auc": mean,
            "per_class_auc": per}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=12,
                    help="patch grid (must match a cached *_patches_g{grid}.npz)")
    args = ap.parse_args()
    grid = args.grid

    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    # For large grids (e.g. 20 -> 53 GB trainval) load patches as memmap and
    # slice by index per batch to avoid copying the whole array into RAM.
    big = grid >= 20
    logger.info(f"Loading cached patch features (grid={grid}, mmap={big})...")
    tv = load_patches("trainval", grid, mmap=big)
    te = load_patches("test", grid, mmap=big)
    classes = tv["classes"]
    pids = name_to_pid()
    tr_idx, va_idx = split_train_val_indices(tv["names"], pids)
    if big:
        # Keep arrays as memmap; pass indices to the dataset for per-batch slicing.
        X_tr, y_tr = tv["patches"], tv["labels"]
        X_va, y_va = tv["patches"], tv["labels"]
        X_te, y_te = te["patches"], te["labels"]
    else:
        X_tr, y_tr = tv["patches"][tr_idx], tv["labels"][tr_idx]
        X_va, y_va = tv["patches"][va_idx], tv["labels"][va_idx]
        X_te, y_te = te["patches"], te["labels"]
        tr_idx = va_idx = None
    logger.info(f"  train={len(tr_idx) if big else len(X_tr)} "
          f"val={len(va_idx) if big else len(X_va)} test={len(X_te)} "
          f"tokens={X_tr.shape[1]}")

    # MLP CLS baseline reference (from 04_probe_mlp.py)
    baseline = 0.8024
    try:
        with open(RESULTS_DIR / "probe_compare.json", encoding="utf-8") as f:
            prev = json.load(f)
        for r in prev.get("results", []):
            if r["config"] == "mlp":
                baseline = r["test_mean_auc"]
    except FileNotFoundError:
        pass
    logger.info(f"  MLP baseline (CLS): {baseline:.4f}")

    logger.info("\nTraining attn_pool ...")
    if big:
        r = run_attnpool(X_tr, y_tr, X_va, y_va, X_te, y_te,
                         tr_idx=tr_idx, va_idx=va_idx,
                         batch_size=256, num_workers=0)
    else:
        # num_workers=0: data is already in RAM (small grid) and Windows spawn
        # would have to pickle the whole dataset to each worker (>pickle limit
        # for ~26 GB). GPU training, not data loading, is the bottleneck here.
        r = run_attnpool(X_tr, y_tr, X_va, y_va, X_te, y_te,
                         num_workers=0)
    logger.info(f"  val {r['val_mean_auc']:.4f} @ ep{r['best_epoch']}  "
          f"TEST {r['test_mean_auc']:.4f}")

    delta = r["test_mean_auc"] - baseline
    per = {classes[c]: (None if np.isnan(r["per_class_auc"][c])
                        else float(r["per_class_auc"][c]))
           for c in range(len(classes))}

    out = {"classes": classes, "grid": grid, "mlp_cls_baseline_auc": baseline,
           "attn_pool_test_auc": r["test_mean_auc"],
           "delta_vs_mlp": round(delta, 4),
           "val_mean_auc": r["val_mean_auc"], "best_epoch": r["best_epoch"],
           "per_class_auc": per,
           "elapsed_sec": round(time.time() - t0, 1)}
    out_path = RESULTS_DIR / (f"attnpool_compare.json" if grid == 12
                            else f"attnpool_g{grid}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    logger.info("\n=== ATTENTION-POOL vs MLP (test mean AUROC) ===")
    logger.info(f"  mlp (CLS)     {baseline:.4f}")
    logger.info(f"  attn_pool g{grid}  {r['test_mean_auc']:.4f}  (Δ {delta:+.4f})")
    logger.info(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
