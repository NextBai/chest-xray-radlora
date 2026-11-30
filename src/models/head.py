"""Linear probe + BCE + focal loss for 14-class multi-label classification.

Used by the downstream training script (train.py). The frozen backbone's
768-d embeddings feed a single linear layer. Focal loss + stratified sampling
address the heavy class imbalance (No Finding dominates; Hernia rare).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBED_DIM, NUM_CLASSES, FOCAL_GAMMA


class LinearProbe(nn.Module):
    """Single linear layer on top of frozen 768-d embeddings."""

    def __init__(self, dim: int = EMBED_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MLPProbe(nn.Module):
    """Two-layer MLP head on frozen 768-d embeddings.

    Stronger than the linear probe — tests whether the frozen Rad-DINO
    embedding carries more separability than a linear boundary can use.
    LayerNorm + GELU + dropout for stable, regularized training. Still a
    probe (no backbone tuning), so gains attribute to the embedding, not
    new representation learning.
    """

    def __init__(self, dim: int = EMBED_DIM, hidden: int = 512,
                 num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.drop(self.act(self.fc1(x)))
        return self.fc2(x)


class AttentionPoolProbe(nn.Module):
    """Attention-pooling head over frozen Rad-DINO patch tokens.

    Inputs are pooled patch tokens [B, N, 768] (e.g. grid=12 -> N=144).
    A learnable query attends over all patch tokens via multi-head
    scaled-dot-product attention (PyTorch native SDPA — sm_120 safe, no
    FlashAttention-4), producing a task-specific [B, 768] summary that is
    then fed through the same MLP block as MLPProbe.

    Motivation: the single CLS token discards local spatial detail, which
    CheXFound-GLoRI and Rad-DINO^AP show is the bottleneck for weak
    multi-label classes (Pneumonia / Infiltration / Consolidation). This
    head stays on the frozen backbone (still a probe) but recovers
    patch-level locality via cross-attention.
    """

    def __init__(self, dim: int = EMBED_DIM, num_heads: int = 8,
                 num_classes: int = NUM_CLASSES, hidden: int = 512,
                 dropout: float = 0.4, num_queries: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_queries = num_queries
        self.out_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        x = self.norm(x)
        b = x.shape[0]
        q = self.queries.unsqueeze(0).expand(b, -1, -1)         # [B, nq, D]
        q = self.q_proj(q).view(b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        # SDPA: q [B,H,nq,hd], k/v [B,H,N,hd] -> [B,H,nq,hd]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, self.num_queries, -1)  # [B, nq, D]
        out = out.mean(dim=1)                                  # [B, D]
        out = self.out_norm(out)
        out = self.drop(self.act(self.fc1(out)))
        return self.fc2(out)


class GLoRIProbe(nn.Module):
    """GLoRI-style disease-specific attention head (IEEE TMI 2025, arxiv 2502.05142).

    Simplified local branch of CheXFound+GLoRI: instead of one shared query
    summarizing all 14 classes (AttentionPoolProbe), each pathology class owns
    a learnable query that independently attends over the patch tokens. Each
    query's output -> its own logit (DETR-style class query), so Pneumonia
    (lower lobe) and Pneumothorax (apex) no longer compete for one spatial focus.

    Designed for full-res grid=37 (1369 tokens) where the local branch has
    patch-level locality to localize diffuse opacities (Infiltration/
    Consolidation/Pneumonia/Atelectasis — the four classes capping the mean at
    0.8458). On grid=12 (144 tokens) it still works but loses the resolution
    that motivates it; A/B both grids to isolate the resolution effect.

    Input [B, N, 768] (N=grid^2) -> [B, 14]. Same contract as AttentionPoolProbe
    so 07/15/infer consume it unchanged (head selected via --head). Global CLS
    fusion is deferred to v2 — pure local first; A/B decides if global context
    is worth the backbone change (RadDinoLoRA currently drops CLS).
    """

    def __init__(self, dim: int = EMBED_DIM, num_heads: int = 8,
                 num_classes: int = NUM_CLASSES, hidden: int = 512,
                 dropout: float = 0.4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_classes = num_classes
        self.out_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 1)   # per-class: 1 logit per query (not 14)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D] patch tokens (N=grid^2, e.g. 144 or 1369)
        x = self.norm(x)
        b, n, d = x.shape
        c = self.num_classes
        q = self.queries.unsqueeze(0).expand(b, -1, -1)          # [B, C, D]
        q = self.q_proj(q).view(b, c, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,C,hd]
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,N,hd]
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,N,hd]
        out = F.scaled_dot_product_attention(q, k, v)            # [B,H,C,hd]
        out = out.transpose(1, 2).reshape(b, c, d)              # [B, C, D]
        out = self.out_norm(out)
        out = self.drop(self.act(self.fc1(out)))                 # [B, C, hidden]
        return self.fc2(out).squeeze(-1)                         # [B, C]


def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               gamma: float = FOCAL_GAMMA, alpha: torch.Tensor | None = None) -> torch.Tensor:
    """Multi-label focal loss. logits:[B,C]; targets:[B,C] multi-hot float.

    Supports SOFT targets (Rank 2 teacher soft-label mix, values in [0,1] not
    just 0/1): the standard hard focal pt = where(t>0, p, 1-p) is replaced by a
    continuous pt = t*p + (1-t)*(1-p) when targets are non-binary, which
    interpolates the focal modulator smoothly between the positive/negative
    branches. Soft targets are detected by checking if any value is in (eps, 1-eps).
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    # Soft-target detection: any target strictly between 0 and 1 -> soft path.
    soft = ((targets > 1e-4) & (targets < 1 - 1e-4)).any()
    if soft:
        pt = targets * p + (1.0 - targets) * (1.0 - p)
    else:
        pt = torch.where(targets > 0, p, 1.0 - p)
    loss = bce * (1.0 - pt).pow(gamma)
    if alpha is not None:
        loss = loss * alpha.to(loss.dtype)
    return loss.mean()


if __name__ == "__main__":
    # Shape contract: both heads map [B, N, 768] -> [B, 14] on both grids.
    for n in (144, 1369):
        for name, cls in (("attnpool", AttentionPoolProbe), ("glori", GLoRIProbe)):
            m = cls()
            y = m(torch.randn(2, n, 768))
            assert y.shape == (2, 14), f"{name} g{n}: {y.shape}"
    ap, gp = AttentionPoolProbe(), GLoRIProbe()
    n_ap = sum(p.numel() for p in ap.parameters())
    n_gp = sum(p.numel() for p in gp.parameters())
    print(f"attnpool params: {n_ap:,}  glori params: {n_gp:,}  (Δ {n_gp-n_ap:+,})")
    print("head shape contract OK (144 & 1369 tokens, both heads)")
