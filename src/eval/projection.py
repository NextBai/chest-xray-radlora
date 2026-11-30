"""2D projection of cached embeddings (PCA + t-SNE subsample).

PCA on all points (fast, deterministic) + t-SNE on a stratified random
subsample (nonlinear structure). Colour by primary class (first positive label;
No Finding = grey). sklearn only -> no umap dependency.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False


def _primary_class(labels: np.ndarray) -> np.ndarray:
    """First positive class index per row; -1 = No Finding."""
    out = np.full(len(labels), -1, dtype=np.int32)
    for i in range(len(labels)):
        pos = np.where(labels[i] > 0)[0]
        if len(pos):
            out[i] = int(pos[0])
    return out


def _scatter(z: np.ndarray, prim: np.ndarray, classes: list[str],
             out_path: Path, title: str) -> None:
    names = ["No Finding"] + classes
    colors = plt.cm.tab20(np.linspace(0, 1, len(names)))
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, name in enumerate(names):
        m = (prim == (k - 1))
        if m.any():
            ax.scatter(z[m, 0], z[m, 1], s=2, alpha=0.35,
                       color=colors[k], label=name)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, loc="best", framealpha=0.7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def project_pca(emb: np.ndarray, labels: np.ndarray, classes: list[str],
                out_path: Path, seed: int = 42) -> dict:
    if not _HAS_MPL:
        return {"path": None, "reason": "matplotlib unavailable"}
    from sklearn.decomposition import PCA
    z = PCA(n_components=2, random_state=seed).fit_transform(emb)
    _scatter(z, _primary_class(labels), classes, out_path, "Rad-DINO embeddings — PCA 2D")
    return {"path": str(out_path), "n_points": int(len(emb))}


def project_tsne(emb: np.ndarray, labels: np.ndarray, classes: list[str],
                 out_path: Path, n: int = 8000, seed: int = 42) -> dict:
    if not _HAS_MPL:
        return {"path": None, "reason": "matplotlib unavailable"}
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), min(n, len(emb)), replace=False)
    z = TSNE(n_components=2, init="pca", learning_rate="auto",
             random_state=seed).fit_transform(emb[idx])
    _scatter(z, _primary_class(labels[idx]), classes, out_path,
             "Rad-DINO embeddings — t-SNE 2D (subsample)")
    return {"path": str(out_path), "n_points": int(len(idx))}
