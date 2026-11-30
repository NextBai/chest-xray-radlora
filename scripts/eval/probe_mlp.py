"""Compare linear vs MLP probe, plain vs class-balanced sampling, on cached embeddings.

Reuses the same patient-disjoint split and seed as 03_validate_features.py.
Four configs -> test per-class AUROC + mean. Reports whether a stronger head
and/or balanced sampling lifts AUROC above the linear baseline (0.7950).

Outputs cache/probe_compare.json.

Usage:
  python scripts/eval/probe_mlp.py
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

from config import RESULTS_DIR, EMBED_DIM, NUM_CLASSES, LR, EPOCHS, FOCAL_GAMMA, SEED
from eval.data import load_features, name_to_pid, split_train_val_indices
from eval.probe import per_class_auc
from eval.sampler import effective_weights, WeightedSampler
from models.head import LinearProbe, MLPProbe, focal_loss

DEVICE = "cuda"


def _score(model, X):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 4096):
            out.append(torch.sigmoid(model(X[i:i + 4096])).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def run_one(name, make_model, X_tr, y_tr, X_va, y_va, X_te, y_te,
            balanced: bool, epochs: int = EPOCHS, batch_size: int = 1024) -> dict:
    torch.manual_seed(SEED)
    model = make_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    Xtr = torch.from_numpy(X_tr).to(DEVICE)
    ytr = torch.from_numpy(y_tr).to(DEVICE)
    Xva = torch.from_numpy(X_va).to(DEVICE)

    if balanced:
        w = effective_weights(y_tr)
        sampler = WeightedSampler(w, num_samples=len(X_tr), seed=SEED)
        ds = TensorDataset(Xtr, ytr)
        dl = DataLoader(ds, batch_size=batch_size, sampler=sampler)

    best = {"auc": -1.0, "state": None, "ep": -1}
    for ep in range(epochs):
        model.train()
        if balanced:
            for xb, yb in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = focal_loss(logits, yb, gamma=FOCAL_GAMMA)
                opt.zero_grad(); loss.backward(); opt.step()
        else:
            perm = torch.randperm(len(Xtr), device=DEVICE)
            for s in range(0, len(Xtr), batch_size):
                idx = perm[s:s + batch_size]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(Xtr[idx])
                    loss = focal_loss(logits, ytr[idx], gamma=FOCAL_GAMMA)
                opt.zero_grad(); loss.backward(); opt.step()
        _, mean = per_class_auc(y_va, _score(model, Xva))
        if mean > best["auc"]:
            best = {"auc": mean, "ep": ep,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    per, mean = per_class_auc(y_te, _score(model, torch.from_numpy(X_te).to(DEVICE)))
    return {"config": name, "val_mean_auc": best["auc"], "best_epoch": best["ep"],
            "test_mean_auc": mean, "per_class_auc": per}


def main() -> None:
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    logger.info("Loading cached features...")
    tv = load_features("trainval")
    te = load_features("test")
    classes = tv["classes"]
    pids = name_to_pid()
    tr_idx, va_idx = split_train_val_indices(tv["names"], pids)
    X_tr, y_tr = tv["emb"][tr_idx], tv["labels"][tr_idx]
    X_va, y_va = tv["emb"][va_idx], tv["labels"][va_idx]
    X_te, y_te = te["emb"], te["labels"]
    logger.info(f"  train={len(tr_idx)} val={len(va_idx)} test={len(X_te)}")

    configs = [
        ("linear", lambda: LinearProbe(EMBED_DIM, NUM_CLASSES), False),
        ("linear+balanced", lambda: LinearProbe(EMBED_DIM, NUM_CLASSES), True),
        ("mlp", lambda: MLPProbe(EMBED_DIM, 512, NUM_CLASSES), False),
        ("mlp+balanced", lambda: MLPProbe(EMBED_DIM, 512, NUM_CLASSES), True),
    ]
    results = []
    for name, mk, bal in configs:
        logger.info(f"\nTraining {name} ...")
        r = run_one(name, mk, X_tr, y_tr, X_va, y_va, X_te, y_te, balanced=bal)
        logger.info(f"  val {r['val_mean_auc']:.4f} @ ep{r['best_epoch']}  "
              f"TEST {r['test_mean_auc']:.4f}")
        r["per_class_auc"] = {classes[c]: (None if np.isnan(r["per_class_auc"][c])
                                            else float(r["per_class_auc"][c]))
                              for c in range(len(classes))}
        results.append(r)

    out = {"classes": classes, "baseline_linear_auc": 0.7950,
           "results": results, "elapsed_sec": round(time.time() - t0, 1)}
    with open(RESULTS_DIR / "probe_compare.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    logger.info("\n=== HEAD COMPARISON (test mean AUROC) ===")
    best_auc = max(x["test_mean_auc"] for x in results)
    for r in results:
        flag = "  <-- best" if r["test_mean_auc"] == best_auc else ""
        logger.info(f"  {r['config']:20s} {r['test_mean_auc']:.4f}{flag}")
    logger.info(f"\nSaved: {RESULTS_DIR / 'probe_compare.json'}")


if __name__ == "__main__":
    main()
