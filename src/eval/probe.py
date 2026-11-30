"""Linear probe on cached embeddings + per-class AUROC (feature-quality protocol).

A single linear layer (768->14) is the standard feature-quality probe: linear
separability of the frozen embedding = feature quality. BCE + focal loss +
shuffled mini-batches address the 14-class imbalance (No Finding dominant,
Hernia rare). Trained on GPU (bf16-unneeded here; fp32 matmul precision high).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import EMBED_DIM, NUM_CLASSES, LR, EPOCHS, FOCAL_GAMMA, SEED
from models.head import LinearProbe, focal_loss


def per_class_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-class AUROC + macro mean. Classes with a single label state -> NaN."""
    n = y_true.shape[1]
    per = np.full(n, np.nan, dtype=np.float64)
    for c in range(n):
        s = y_true[:, c].sum()
        if s == 0 or s == len(y_true):
            continue
        per[c] = roc_auc_score(y_true[:, c], y_score[:, c])
    return per, float(np.nanmean(per))


@torch.no_grad()
def _score(model: LinearProbe, X: torch.Tensor) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), 4096):
        out.append(torch.sigmoid(model(X[i:i + 4096])).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
                epochs: int = EPOCHS, lr: float = LR, gamma: float = FOCAL_GAMMA,
                seed: int = SEED, device: str = "cuda",
                batch_size: int = 1024) -> dict:
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model = LinearProbe(EMBED_DIM, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    Xtr = torch.from_numpy(X_tr).to(device)
    ytr = torch.from_numpy(y_tr).to(device)
    Xva = torch.from_numpy(X_va).to(device)
    yva_np = y_va
    n = len(Xtr)

    best = {"val_mean_auc": -1.0, "state": None, "epoch": -1}
    history: list[dict] = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        last_loss = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            logits = model(Xtr[idx])
            loss = focal_loss(logits, ytr[idx], gamma=gamma)
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        _, mean = per_class_auc(yva_np, _score(model, Xva))
        history.append({"epoch": ep, "val_mean_auc": mean, "loss": last_loss})
        if mean > best["val_mean_auc"]:
            best = {"val_mean_auc": mean, "epoch": ep,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return {"model": model, "history": history,
            "best_val_mean_auc": best["val_mean_auc"], "best_epoch": best["epoch"]}


def evaluate(model: LinearProbe, X: np.ndarray, y: np.ndarray,
             device: str = "cuda") -> dict:
    Xt = torch.from_numpy(X).to(device)
    score = _score(model, Xt)
    per, mean = per_class_auc(y, score)
    return {"per_class_auc": per, "mean_auc": mean}
