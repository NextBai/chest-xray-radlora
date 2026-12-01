"""Embedding-geometry diagnostics: per-class separation + same-patient sanity.

Two complementary measures on the cached trainval embeddings:

  per_class_separation  — cosine geometry, one-vs-rest per class:
                           between(positives<->negatives) / within(positives).
  same_patient_vs_random — RAW L2 distance reproducing the A/B sanity metric
                           from an earlier CLAHE / lung-masking comparison
                           (作者本機歷史記錄，未隨倉附上證據檔):
                           baseline same-patient ~11.69, random ~17.75,
                           separation ~1.52. Confirms the delivered baseline.
"""
from __future__ import annotations

import numpy as np


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def per_class_separation(emb: np.ndarray, labels: np.ndarray,
                         max_pairs: int = 200_000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    Xn = _l2_normalize(emb)
    per: dict[int, dict] = {}
    for c in range(labels.shape[1]):
        pos = np.where(labels[:, c] == 1)[0]
        neg = np.where(labels[:, c] == 0)[0]
        if len(pos) < 2 or len(neg) < 1:
            continue
        wp = min(max_pairs, len(pos) * (len(pos) - 1) // 2)
        i1 = rng.choice(pos, wp)
        i2 = rng.choice(pos, wp)
        within = float(np.mean(np.sum((Xn[i1] - Xn[i2]) ** 2, axis=1)))
        bp = min(max_pairs, len(pos) * len(neg))
        j1 = rng.choice(pos, bp)
        j2 = rng.choice(neg, bp)
        between = float(np.mean(np.sum((Xn[j1] - Xn[j2]) ** 2, axis=1)))
        per[c] = {"within": within, "between": between,
                  "separation": between / (within + 1e-8), "n_pos": int(len(pos))}
    ow = float(np.mean([v["within"] for v in per.values()]))
    ob = float(np.mean([v["between"] for v in per.values()]))
    return {"per_class": per, "overall_within": ow, "overall_between": ob,
            "overall_separation": ob / (ow + 1e-8)}


def same_patient_vs_random(emb: np.ndarray, names: list[str],
                           pids: dict[str, int], n_pairs: int = 20_000,
                           seed: int = 42) -> dict:
    """Raw-L2 same-patient vs random-pair distance (matches the A/B metric)."""
    rng = np.random.default_rng(seed)
    pid_arr = np.array([pids[n] for n in names])
    by_pid: dict[int, list[int]] = {}
    for i, p in enumerate(pid_arr):
        by_pid.setdefault(int(p), []).append(i)
    multi = [v for v in by_pid.values() if len(v) >= 2]

    same_d: list[float] = []
    if multi:
        for _ in range(n_pairs):
            grp = multi[rng.integers(len(multi))]
            a, b = rng.choice(grp, 2, replace=False)
            same_d.append(float(np.linalg.norm(emb[a] - emb[b])))
    rand_idx = rng.integers(0, len(emb), (n_pairs, 2))
    rand_d = [float(np.linalg.norm(emb[a] - emb[b])) for a, b in rand_idx]

    same_m = float(np.mean(same_d)) if same_d else float("nan")
    rand_m = float(np.mean(rand_d))
    return {"same_patient_dist": same_m, "random_dist": rand_m,
            "separation": rand_m / (same_m + 1e-8), "n_pairs": n_pairs}
