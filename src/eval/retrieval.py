"""k-NN retrieval reuse check on cached embeddings.

trainval = database, test = queries. Cosine k-NN (dot product on L2-normalized
vectors, chunked on GPU). Per-class recall@k = among queries with label c, the
fraction whose top-k retrieved neighbours also have c. mAP@k = label-level mean
average precision. Demonstrates the same embeddings serve a retrieval task
without any retraining -> reusability.
"""
from __future__ import annotations

import numpy as np
import torch


def knn_reuse(train_emb: np.ndarray, train_labels: np.ndarray,
              query_emb: np.ndarray, query_labels: np.ndarray,
              k: int = 5, k_map: int = 10, device: str = "cuda",
              chunk: int = 1024) -> dict:
    tr = torch.from_numpy(train_emb).to(device)
    tr = tr / (tr.norm(dim=1, keepdim=True) + 1e-8)
    q = torch.from_numpy(query_emb).to(device)
    q = q / (q.norm(dim=1, keepdim=True) + 1e-8)
    tr_lab = torch.from_numpy(train_labels.astype(np.float32)).to(device)
    q_lab_np = query_labels.astype(np.float32)
    nq, C = q_lab_np.shape

    rec_hits = np.zeros(C, dtype=np.float64)
    rec_tot = np.zeros(C, dtype=np.float64)
    ap_sum = np.zeros(C, dtype=np.float64)
    ap_tot = np.zeros(C, dtype=np.float64)

    with torch.no_grad():
        for s in range(0, nq, chunk):
            e = min(s + chunk, nq)
            sim = q[s:e] @ tr.T                       # [b, N_tr] cosine
            topk = sim.topk(k_map, dim=1).indices      # [b, k_map]
            nb_lab = tr_lab[topk].cpu().numpy()        # [b, k_map, C]
            q_chunk = q_lab_np[s:e]                    # [b, C]

            any_hit = (nb_lab[:, :k, :].sum(axis=1) > 0)  # [b, C] recall@k hits
            for c in range(C):
                mask = q_chunk[:, c] > 0
                rec_tot[c] += int(mask.sum())
                rec_hits[c] += float(any_hit[mask, c].sum())
                if mask.sum() == 0:
                    continue
                for qi in np.where(mask)[0]:
                    rel = nb_lab[qi, :, c]
                    n_rel = int(rel.sum())
                    if n_rel == 0:
                        continue
                    cum = np.cumsum(rel)
                    prec = cum / (np.arange(k_map) + 1)
                    ap_sum[c] += float((prec * rel).sum() / min(n_rel, k_map))
                ap_tot[c] += int(mask.sum())

    per_recall = np.where(rec_tot > 0, rec_hits / np.maximum(rec_tot, 1), np.nan)
    per_map = np.where(ap_tot > 0, ap_sum / np.maximum(ap_tot, 1), np.nan)
    return {
        "recall_at_k": per_recall, "k": k,
        "mean_recall_at_k": float(np.nanmean(per_recall)),
        "map_at_k": per_map, "k_map": k_map,
        "mean_map_at_k": float(np.nanmean(per_map)),
    }
