"""Validate cached Rad-DINO embeddings: quality (linear-probe AUROC) + reusability
(k-NN retrieval, embedding geometry, 2D projection). No re-extraction.

Runs on the frozen-baseline caches:
  cache/features/trainval.npz  -> train (patient-disjoint) + val + geometry/retrieval DB
  cache/features/test.npz      -> held-out eval + retrieval queries

Outputs cache/validation_report.json + pca_2d.png + tsne_2d.png.

Usage:
  python scripts/eval/validate_features.py
  python scripts/eval/validate_features.py --skip-tsne
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import RESULTS_DIR, INDEX_DIR
from eval.data import load_features, name_to_pid, split_train_val_indices
from eval.probe import train_probe, evaluate
from eval.geometry import per_class_separation, same_patient_vs_random
from eval.retrieval import knn_reuse
from eval import projection

REPORT = RESULTS_DIR / "validation_report.json"


def _clean(arr: np.ndarray, classes: list[str]) -> dict:
    return {classes[c]: (None if np.isnan(arr[c]) else float(arr[c]))
            for c in range(len(classes))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--skip-tsne", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    logger.info("Loading cached features...")
    tv = load_features("trainval")
    te = load_features("test")
    classes = tv["classes"]
    logger.info(f"  trainval: {tv['emb'].shape}  test: {te['emb'].shape}")

    pids = name_to_pid()
    tr_idx, va_idx = split_train_val_indices(tv["names"], pids)
    X_tr, y_tr = tv["emb"][tr_idx], tv["labels"][tr_idx]
    X_va, y_va = tv["emb"][va_idx], tv["labels"][va_idx]
    logger.info(f"  patient-disjoint split: train={len(tr_idx)} val={len(va_idx)}")

    report: dict = {"classes": classes, "n_trainval": len(tv["emb"]),
                    "n_test": len(te["emb"]),
                    "n_train": int(len(tr_idx)), "n_val": int(len(va_idx))}

    # 1) Linear probe AUROC (quality)
    logger.info("\n[1/4] Training linear probe (quality)...")
    pr = train_probe(X_tr, y_tr, X_va, y_va, epochs=args.epochs)
    te_eval = evaluate(pr["model"], te["emb"], te["labels"])
    va_eval = evaluate(pr["model"], X_va, y_va)
    logger.info(f"  best val mean AUROC: {pr['best_val_mean_auc']:.4f} "
          f"@ epoch {pr['best_epoch']}")
    logger.info(f"  TEST mean AUROC: {te_eval['mean_auc']:.4f}")
    for c, name in enumerate(classes):
        v = te_eval["per_class_auc"][c]
        logger.info(f"    {name:22s} {v:.4f}")
    report["linear_probe"] = {
        "best_val_mean_auc": pr["best_val_mean_auc"],
        "best_epoch": pr["best_epoch"],
        "test_mean_auc": te_eval["mean_auc"],
        "val_mean_auc": va_eval["mean_auc"],
        "test_per_class_auc": _clean(te_eval["per_class_auc"], classes),
    }

    # 2) Embedding geometry
    logger.info("\n[2/4] Embedding geometry...")
    sep = per_class_separation(tv["emb"], tv["labels"])
    spr = same_patient_vs_random(tv["emb"], tv["names"], pids)
    logger.info(f"  overall class separation: {sep['overall_separation']:.4f} "
          f"(within {sep['overall_within']:.4f} / between {sep['overall_between']:.4f})")
    logger.info(f"  same-patient vs random: {spr['separation']:.4f} "
          f"(same {spr['same_patient_dist']:.4f} / random {spr['random_dist']:.4f}) "
          f"[A/B baseline ~1.52]")
    report["geometry"] = {"class_separation": sep, "same_patient_vs_random": spr}

    # 3) k-NN retrieval (reusability)
    logger.info("\n[3/4] k-NN retrieval (reusability)...")
    knn = knn_reuse(tv["emb"], tv["labels"], te["emb"], te["labels"], k=5, k_map=10)
    logger.info(f"  recall@5: {knn['mean_recall_at_k']:.4f}   "
          f"mAP@10: {knn['mean_map_at_k']:.4f}")
    report["retrieval"] = {
        "recall_at_5": knn["mean_recall_at_k"],
        "map_at_10": knn["mean_map_at_k"],
        "per_class_recall_at_5": _clean(knn["recall_at_k"], classes),
    }

    # 4) 2D projection
    logger.info("\n[4/4] 2D projection...")
    pca = projection.project_pca(tv["emb"], tv["labels"], classes,
                                 RESULTS_DIR / "pca_2d.png")
    report["projection"] = {"pca": pca}
    logger.info(f"  PCA: {pca.get('path')}")
    if not args.skip_tsne:
        tsne = projection.project_tsne(tv["emb"], tv["labels"], classes,
                                       RESULTS_DIR / "tsne_2d.png")
        report["projection"]["tsne"] = tsne
        logger.info(f"  t-SNE: {tsne.get('path')}")

    report["elapsed_sec"] = round(time.time() - t0, 1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"\nReport saved: {REPORT}  ({report['elapsed_sec']}s)")

    logger.info("\n=== SUMMARY ===")
    logger.info(f"  TEST mean AUROC : {te_eval['mean_auc']:.4f}  (CheXNet ref 0.771)")
    logger.info(f"  recall@5        : {knn['mean_recall_at_k']:.4f}")
    logger.info(f"  mAP@10          : {knn['mean_map_at_k']:.4f}")
    logger.info(f"  class separation: {sep['overall_separation']:.4f}")
    logger.info(f"  same-vs-random  : {spr['separation']:.4f}  (baseline ~1.52)")


if __name__ == "__main__":
    main()
