"""Supplementary figures from cached test predictions (no re-inference).

Reads cache/eval_reproduce.npz (probs [N,14], labels [N,14]) produced by
scripts/eval/eval_reproduce.py and generates 4 supplementary figures:
  1. calibration.png      — per-class reliability diagrams + Brier score
  2. threshold_sweep.png  — P/R/F1 vs threshold per class + F1-peak markers
  3. confusion_grid.png   — 14 2x2 heatmaps (TP/FP/FN/TN) in one grid
  4. tsne_pred.png        — t-SNE of per-image 14-d prob vectors, colored by
                            dominant finding (multi-label aware)

No model load, no GPU — pure numpy/sklearn/matplotlib on cached predictions.

Usage:
  python scripts/eval/eval_supplementary.py            # full 25596
  python scripts/eval/eval_supplementary.py --limit 4000  # faster t-SNE smoke
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
import logging

logger = logging.getLogger(__name__)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE
from sklearn.metrics import brier_score_loss

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config import FIGS_DIR, RESULTS_DIR, CLASSES_14

FIG_DIR = FIGS_DIR
NPZ = RESULTS_DIR / "eval_reproduce.npz"
WEAK = {"Pneumonia", "Infiltration", "Consolidation", "Atelectasis", "Nodule"}


def load() -> tuple[np.ndarray, np.ndarray]:
    if not NPZ.exists():
        sys.exit(f"ERROR: {NPZ} not found — run scripts/eval/eval_reproduce.py first.")
    d = np.load(NPZ, allow_pickle=True)
    return d["probs"].astype(np.float32), d["labels"].astype(np.float32)


# ── 1. calibration ──────────────────────────────────────────────────────
def fig_calibration(probs: np.ndarray, y: np.ndarray, out: Path):
    n_bins = 10
    fig, axes = plt.subplots(3, 5, figsize=(16, 9))
    axes = axes.ravel()
    for c, name in enumerate(CLASSES_14):
        ax = axes[c]
        yc, pc = y[:, c], probs[:, c]
        if yc.sum() == 0 or (1 - yc).sum() == 0:
            ax.set_title(f"{name} (n/a)"); ax.axis("off"); continue
        frac_pos, mean_pred = calibration_curve(yc, pc, n_bins=n_bins, strategy="quantile")
        brier = brier_score_loss(yc, pc)
        ax.plot([0, 1], [0, 1], ":", color="gray", label="perfect")
        ax.plot(mean_pred, frac_pos, "s-", color="#d62728" if name in WEAK else "#1f77b4",
                label=f"Brier {brier:.3f}")
        ax.set_title(name, fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="upper left")
        if c % 5 == 0: ax.set_ylabel("frac positive")
        if c >= 9: ax.set_xlabel("mean predicted prob")
    axes[14].axis("off")
    fig.suptitle("Calibration curves (quantile bins, 10) — Brier score per class",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ── 2. threshold sweep ──────────────────────────────────────────────────
def fig_threshold_sweep(probs: np.ndarray, y: np.ndarray, out: Path):
    thrs = np.linspace(0.02, 0.95, 60)
    fig, axes = plt.subplots(3, 5, figsize=(16, 9))
    axes = axes.ravel()
    for c, name in enumerate(CLASSES_14):
        ax = axes[c]
        yc, pc = y[:, c], probs[:, c]
        if yc.sum() == 0:
            ax.set_title(f"{name} (n/a)"); ax.axis("off"); continue
        ps, rs, fs = [], [], []
        for t in thrs:
            pred = (pc >= t).astype(int)
            tp = ((pred == 1) & (yc == 1)).sum()
            fp = ((pred == 1) & (yc == 0)).sum()
            fn = ((pred == 0) & (yc == 1)).sum()
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            ps.append(p); rs.append(r); fs.append(f)
        ps, rs, fs = np.array(ps), np.array(rs), np.array(fs)
        ax.plot(thrs, ps, color="#1f77b4", lw=1, label="P")
        ax.plot(thrs, rs, color="#ff7f0e", lw=1, label="R")
        ax.plot(thrs, fs, color="#2ca02c", lw=1.5, label="F1")
        best_i = int(np.argmax(fs))
        ax.axvline(thrs[best_i], ls="--", color="gray", alpha=0.6)
        ax.scatter([thrs[best_i]], [fs[best_i]], color="#2ca02c", zorder=5, s=12)
        ax.set_title(f"{name}  F1max={fs[best_i]:.3f}@{thrs[best_i]:.2f}", fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=6, loc="lower left")
        if c % 5 == 0: ax.set_ylabel("score")
        if c >= 9: ax.set_xlabel("threshold")
    axes[14].axis("off")
    fig.suptitle("Threshold sweep — P/R/F1 vs decision threshold (dashed = F1 peak)",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ── 3. confusion grid ───────────────────────────────────────────────────
def fig_confusion_grid(probs: np.ndarray, y: np.ndarray, out: Path):
    # Youden-optimal threshold per class (recompute to stay self-contained)
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(3, 5, figsize=(16, 9))
    axes = axes.ravel()
    for c, name in enumerate(CLASSES_14):
        ax = axes[c]
        yc, pc = y[:, c], probs[:, c]
        if yc.sum() == 0 or (1 - yc).sum() == 0:
            ax.set_title(f"{name} (n/a)"); ax.axis("off"); continue
        fpr, tpr, thr = roc_curve(yc, pc)
        t = float(thr[int(np.argmax(tpr - fpr))])
        pred = (pc >= t).astype(int)
        tp = int(((pred == 1) & (yc == 1)).sum())
        fp = int(((pred == 1) & (yc == 0)).sum())
        fn = int(((pred == 0) & (yc == 1)).sum())
        tn = int(((pred == 0) & (yc == 0)).sum())
        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=8)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["neg", "pos"], fontsize=8)
        ax.set_yticklabels(["neg", "pos"], fontsize=8)
        ax.set_xlabel("pred", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        ax.set_title(f"{name}\nP={tp+fp and tp/(tp+fp):.2f} R={tp/(tp+fn):.2f}",
                     fontsize=8)
    axes[14].axis("off")
    fig.suptitle("Per-class 2x2 confusion (Youden-optimal threshold) — TN/FP/FN/TP",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ── 4. t-SNE of prediction space ────────────────────────────────────────
def fig_tsne(probs: np.ndarray, y: np.ndarray, out: Path, limit: int | None):
    n = len(probs)
    if limit and n > limit:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, limit, replace=False)
        probs_s, y_s = probs[idx], y[idx]
        sub = f" (subsample {limit}/{n})"
    else:
        probs_s, y_s, sub = probs, y, ""
    # multi-label: dominant = highest-prob true class, else "No Finding"
    dom = np.full(len(y_s), -1, dtype=int)  # -1 = no finding
    for i in range(len(y_s)):
        pos = np.where(y_s[i] == 1)[0]
        if len(pos) == 0:
            continue
        # dominant = the positive class with highest predicted prob
        dom[i] = pos[np.argmax(probs_s[i, pos])]
    logger.info(f"  t-SNE on {len(probs_s)} samples...")
    emb = TSNE(n_components=2, init="pca", perplexity=40, random_state=42,
               metric="euclidean").fit_transform(probs_s)
    fig, ax = plt.subplots(figsize=(9, 8))
    # No Finding first (gray background), then classes on top
    nf = dom == -1
    ax.scatter(emb[nf, 0], emb[nf, 1], s=4, c="lightgray", alpha=0.25, label="No Finding")
    cmap = plt.get_cmap("tab20")
    for c, name in enumerate(CLASSES_14):
        m = dom == c
        if m.sum() == 0:
            continue
        ax.scatter(emb[m, 0], emb[m, 1], s=6, c=[cmap(c % 20)], alpha=0.7,
                   label=f"{name} ({m.sum()})")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title(f"t-SNE of 14-d predicted probability vectors{sub}\n"
                 f"(color = dominant true finding)")
    ax.legend(loc="best", fontsize=7, ncol=2, framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="cap t-SNE samples (default all 25596)")
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    probs, y = load()
    logger.info(f"loaded {probs.shape}  labels {y.shape}")

    logger.info("1/4 calibration...")
    fig_calibration(probs, y, FIG_DIR / "calibration.png")
    logger.info("2/4 threshold sweep...")
    fig_threshold_sweep(probs, y, FIG_DIR / "threshold_sweep.png")
    logger.info("3/4 confusion grid...")
    fig_confusion_grid(probs, y, FIG_DIR / "confusion_grid.png")
    logger.info("4/4 t-SNE...")
    fig_tsne(probs, y, FIG_DIR / "tsne_pred.png", args.limit)

    logger.info(f"\n4 supplementary figures -> {FIG_DIR}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
