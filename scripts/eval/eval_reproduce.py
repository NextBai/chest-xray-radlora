"""Reproduce LoRA best.pt on full NIH test (25596) + generate eval figures.

Loads best.pt (r16_all_aug_g37, NIH test 0.8462), scores the full held-out test
set, reproduces the headline number, and generates publication figures:
  1. train_curve.png       — train loss + val AUROC vs epoch (dual axis)
  2. per_class_auc_bar.png — 14-class AUROC bar + mean line
  3. roc_curves.png        — per-class ROC + micro/macro
  4. pr_curves.png         — per-class PR + micro/macro (weak classes highlighted)
  5. prf_bar.png           — per-class Precision/Recall/F1 (Youden-optimal threshold)

Multi-label confusion: each class is an independent binary problem. No single
14x14 matrix (argmax would break multi-label semantics). Per-class 2x2 at the
Youden's-J optimal threshold (maximizes TPR-FPR) → P/R/F1.

sm_120 guardrails: bf16 autocast, inference_mode, single-card, no DDP.

Outputs under cache/:
  eval_reproduce.npz        — probs [N,14], labels [N,14], names
  eval_reproduce.json       — full metrics
  figs/{train_curve,per_class_auc_bar,roc_curves,pr_curves,prf_bar}.png

Usage:
  python scripts/eval/eval_reproduce.py --limit 64    # smoke
  python scripts/eval/eval_reproduce.py               # full 25596
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
import logging

logger = logging.getLogger(__name__)
matplotlib.use("Agg")  # no GUI
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             confusion_matrix, f1_score)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import (EMBED_DIM, NUM_CLASSES, CLASSES_14, SEED,
                    NUM_WORKERS, PIN_MEMORY, PREFETCH_FACTOR, LORA_CACHE_DIR,
                    CKPT_DIR, RESULTS_DIR, FIGS_DIR)
from data.labels import (load_entries, assign_splits,
                         patient_disjoint_train_val, multihot, build_image_index)
from data.dataset import NIHLoraCachedDataset, NIHFeatureDataset
from models.backbone import RadDinoLoRA
from models.head import AttentionPoolProbe
from eval.probe import per_class_auc

DEVICE = "cuda"
GRID = 37   # full Rad-DINO patch res (A/B: 0.8462 vs 0.8458 @ g12, zero cost)
DEFAULT_TAG = "r16_all_aug_g37"
RAD_DINO_LORA_BEST = 0.8462  # target reproduction (attnpool g37, A/B winner)

FIG_DIR = FIGS_DIR
# Clinically meaningful grouping for plot emphasis (weak classes per FAQ)
WEAK = {"Pneumonia", "Infiltration", "Consolidation", "Atelectasis", "Nodule"}


def build_model_load_ckpt(tag: str, ckpt_path: str | None = None):
    if ckpt_path:
        ckpt = Path(ckpt_path)
    else:
        ckpt = CKPT_DIR / tag / "best.pt"
    if not ckpt.exists():
        sys.exit(f"ERROR: checkpoint not found: {ckpt}")
    backbone = RadDinoLoRA(grid=GRID, lora_r=16, lora_alpha=16,
                           target_modules="all", grad_ckpt=False).to(DEVICE)
    head = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                              hidden=512, dropout=0.4).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    backbone.net.load_state_dict(ck["lora_sd"], strict=False)
    head.load_state_dict(ck["head_sd"])
    return backbone, head


@torch.inference_mode()
def score(backbone, head, ds, batch=64, workers=NUM_WORKERS,
         compile_on: bool = False) -> np.ndarray:
    backbone.eval(); head.eval()
    pf = PREFETCH_FACTOR if workers > 0 else None
    pw = workers > 0
    dl = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False,
                    pin_memory=PIN_MEMORY, persistent_workers=pw, prefetch_factor=pf)
    out = []
    for x, _, _ in dl:
        if compile_on:
            torch.compiler.cudagraph_mark_step_begin()
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            feats = backbone(x)
            logits = head(feats.float())
        out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximizing TPR - FPR (Youden's J)."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def per_class_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """AUROC + Youden-optimal P/R/F1 + 2x2 counts per class."""
    out = {}
    for c, name in enumerate(CLASSES_14):
        yc, pc = y[:, c], p[:, c]
        auc = float(roc_auc_score(yc, pc)) if yc.sum() > 0 and (1 - yc).sum() > 0 else float("nan")
        thr = youden_threshold(yc, pc)
        pred = (pc >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[name] = {"auc": auc, "threshold": thr, "precision": prec,
                     "recall": rec, "f1": f1, "tp": int(tp), "fp": int(fp),
                     "fn": int(fn), "tn": int(tn)}
    return out


# ── figures ──────────────────────────────────────────────────────────────
def fig_train_curve(history_path: Path, out: Path):
    h = json.load(open(history_path, encoding="utf-8"))
    hist = h["history"]
    eps = [e["epoch"] for e in hist]
    loss = [e["train_loss"] for e in hist]
    vauc = [e["val_mean_auc"] for e in hist]
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(eps, loss, "o-", color="#d62728", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax2 = ax1.twinx()
    ax2.plot(eps, vauc, "s-", color="#1f77b4", label="val AUROC")
    ax2.set_ylabel("val mean AUROC", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    best_ep = h["best"]["ep"]
    ax2.axvline(best_ep, ls="--", color="gray", alpha=0.6, label=f"best ep{best_ep}")
    plt.title("LoRA all-linear+cosine — training curve (5 ep)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_auc_bar(per: dict, mean_auc: float, out: Path):
    names = CLASSES_14
    aucs = [per[n]["auc"] for n in names]
    colors = ["#d62728" if n in WEAK else "#1f77b4" for n in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, aucs, color=colors)
    ax.axvline(mean_auc, ls="--", color="black", label=f"mean {mean_auc:.4f}")
    ax.axvline(0.5, ls=":", color="gray", alpha=0.5)
    ax.set_xlim(0.5, 1.0); ax.set_xlabel("test AUROC")
    ax.set_title("Per-class AUROC (red = weak class per NIH FAQ)")
    ax.legend(loc="lower right")
    for b, v in zip(bars, aucs):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_roc(y: np.ndarray, p: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    # per-class
    for c, name in enumerate(CLASSES_14):
        yc, pc = y[:, c], p[:, c]
        if yc.sum() == 0: continue
        fpr, tpr, _ = roc_curve(yc, pc)
        lw = 2.0 if name in WEAK else 0.8
        col = "#d62728" if name in WEAK else None
        ax.plot(fpr, tpr, lw=lw, color=col, alpha=0.9 if name in WEAK else 0.4,
                label=f"{name} ({roc_auc_score(yc,pc):.2f})" if name in WEAK else None)
    # micro/macro
    fpr_m, tpr_m, _ = roc_curve(y.ravel(), p.ravel())
    ax.plot(fpr_m, tpr_m, "k-", lw=2.5, label=f"micro ({roc_auc_score(y.ravel(),p.ravel()):.4f})")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC curves (red = weak classes)")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_pr(y: np.ndarray, p: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, name in enumerate(CLASSES_14):
        yc, pc = y[:, c], p[:, c]
        if yc.sum() == 0: continue
        prec, rec, _ = precision_recall_curve(yc, pc)
        lw = 2.0 if name in WEAK else 0.8
        col = "#d62728" if name in WEAK else None
        ax.plot(rec, prec, lw=lw, color=col,
                alpha=0.9 if name in WEAK else 0.4,
                label=name if name in WEAK else None)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("PR curves (red = weak classes)")
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_prf_bar(per: dict, out: Path):
    names = CLASSES_14
    p = [per[n]["precision"] for n in names]
    r = [per[n]["recall"] for n in names]
    f = [per[n]["f1"] for n in names]
    x = np.arange(len(names)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, p, w, label="precision", color="#1f77b4")
    ax.bar(x, r, w, label="recall", color="#ff7f0e")
    ax.bar(x + w, f, w, label="F1", color="#2ca02c")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("score (Youden-optimal threshold)")
    ax.set_title("Per-class Precision / Recall / F1")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def build_infer_dataset(df, split: str):
    """Inference dataset: prefer the offline 518px cache (fast); fall back to
    raw PNG via NIHFeatureDataset if the cache is absent (reproducible, slower —
    PNG decode + resize per item). Same (x, y, name) contract either way."""
    if (LORA_CACHE_DIR / split).exists():
        return NIHLoraCachedDataset(df, split=split)
    logger.info(f"  (lora_imgs/{split} absent — raw PNG fallback, slower)")
    return NIHFeatureDataset(df, image_index=build_image_index())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="path to best.pt (overrides --tag lookup)")
    ap.add_argument("--data-root", type=str, default=None,
                    help="override NIH data root directory")
    ap.add_argument("--out", type=str, default=None,
                    help="override output directory for results + figures")
    ap.add_argument("--target_auc", type=float, default=RAD_DINO_LORA_BEST,
                    help="headline AUC to reproduce (display only); override for "
                         "non-default tags, e.g. 0.8458 for r16_all_aug.")
    ap.add_argument("--batch", type=int, default=64,
                    help="eval batch (forward-only; the bs>=48 disaster was a "
                         "TRAINING finding — eval VRAM ~6GB at 64, safe)")
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile backbone+head (mode=reduce-overhead) for "
                         "the 25k eval. OFF by default to protect the 0.8458 repro. "
                         "sm_120 eval-path CUDAGraphs UNVERIFIED — on failure falls "
                         "back to eager. 07's compile failed on BACKWARD; eval is "
                         "forward-only so may succeed where 07 didn't.")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True  # fixed 518² → autotune conv algos

    # Apply overrides
    from config import RESULTS_DIR as _DEFAULT_RESULTS, FIGS_DIR as _DEFAULT_FIGS
    out_dir = Path(args.out) if args.out else _DEFAULT_RESULTS
    fig_dir = Path(args.out) / "figs" if args.out else _DEFAULT_FIGS
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. test set
    if args.data_root:
        import config
        config.DATA_ROOT = Path(args.data_root)
        config.ENTRY_CSV = config.DATA_ROOT / "Data_Entry_2017.csv"
        config.TRAIN_VAL_LIST = config.DATA_ROOT / "train_val_list.txt"
        config.TEST_LIST = config.DATA_ROOT / "test_list.txt"
    df = assign_splits(load_entries())
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.limit:
        test_df = test_df.head(args.limit)
    logger.info(f"test set: {len(test_df)} imgs")
    ds = build_infer_dataset(test_df, "test")

    # 2. model + infer
    backbone, head = build_model_load_ckpt(args.tag, args.ckpt)
    compile_on = False
    if args.compile:
        try:
            backbone = torch.compile(backbone, mode="reduce-overhead")
            head = torch.compile(head, mode="reduce-overhead")
            compile_on = True
            logger.info(f"  torch.compile: on(reduce-overhead)")
        except Exception as e:
            logger.info(f"  torch.compile FAILED -> eager fallback: {e}")
    logger.info(f"loaded best.pt ({args.tag}), running inference...")
    probs = score(backbone, head, ds, batch=args.batch, workers=args.workers,
                  compile_on=compile_on)
    y = np.stack([multihot(r) for r in test_df["labels"]])
    names = list(test_df["image"])
    logger.info(f"  probs {probs.shape}  y {y.shape}  {time.time()-t0:.0f}s")

    # 3. reproduce headline
    per, mean = per_class_auc(y, probs)
    logger.info(f"  reproduced mean AUROC: {mean:.4f}  (target {RAD_DINO_LORA_BEST})")

    # 4. full per-class metrics (Youden)
    metrics = per_class_metrics(y, probs)
    # micro/macro
    micro_auc = float(roc_auc_score(y.ravel(), probs.ravel()))
    macro_auc = float(np.nanmean([metrics[n]["auc"] for n in CLASSES_14]))

    # 5. save npz + json
    np.savez_compressed(out_dir / "eval_reproduce.npz",
                        probs=probs, labels=y, names=np.array(names))
    out = {
        "model": "rad-dino-lora-all-linear-cosine",
        "checkpoint_tag": args.tag,
        "checkpoint_path": str(args.ckpt) if args.ckpt else None,
        "test_n": len(test_df),
        "target_auc": args.target_auc,
        "reproduced_mean_auc": float(mean),
        "micro_auc": micro_auc, "macro_auc": macro_auc,
        "per_class": metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "eval_reproduce.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # 6. figures
    hist_path = CKPT_DIR / args.tag / "history.json"
    fig_train_curve(hist_path, fig_dir / "train_curve.png")
    fig_auc_bar(metrics, mean, fig_dir / "per_class_auc_bar.png")
    fig_roc(y, probs, fig_dir / "roc_curves.png")
    fig_pr(y, probs, fig_dir / "pr_curves.png")
    fig_prf_bar(metrics, fig_dir / "prf_bar.png")
    logger.info(f"  figures -> {fig_dir}")

    # 7. console summary
    logger.info(f"\n=== Reproduction summary (n={len(test_df)}) ===")
    logger.info(f"  target  {RAD_DINO_LORA_BEST:.4f}")
    logger.info(f"  repro   {mean:.4f}  (Δ {mean-RAD_DINO_LORA_BEST:+.4f})")
    logger.info(f"  micro   {micro_auc:.4f}   macro {macro_auc:.4f}")
    logger.info(f"\n  {'class':22s} {'AUC':>6} {'thr':>6} {'P':>6} {'R':>6} {'F1':>6}")
    for n in CLASSES_14:
        m = metrics[n]
        logger.info(f"  {n:22s} {m['auc']:.4f} {m['threshold']:.3f} "
              f"{m['precision']:.3f} {m['recall']:.3f} {m['f1']:.3f}")
    logger.info(f"\nSaved: {out_dir/'eval_reproduce.json'}")


if __name__ == "__main__":
    main()
