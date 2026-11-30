"""DINOv3 frozen feature extractor (RTX 5090 Blackwell sm_120).

Meta AI 2025-08 SSL foundation model (arXiv:2508.10104). ViT-L/16 pretrained
on LVD-1689M web images with Gram Anchoring (addresses dense-feature
degradation during long training → directly benefits patch-token attention-pool).

Coexists with Rad-DINO (backbone.py); 區分命名不覆蓋前身. 階段 A = ViT-L/16
frozen + AttentionPoolProbe. 漸進 A→B→C 由皇上聖裁 (B=ViT-7B, C=LoRA).

Key differences vs Rad-DINO (driven by config, not hardcoded):
  - embed_dim: 1024 (Rad-DINO 768) → head takes dim=1024 as a param, code unchanged
  - patch size: 16 (Rad-DINO 14) → input must be a multiple of 16 (512² chosen)
  - last_hidden_state layout: [CLS, 4 register tokens, 1024 patch tokens]
    → patch tokens start at index 1+num_register_tokens (NOT 1). The register
    count is read dynamically from config (DINOv3_REGISTER is the documented
    default; the real source of truth is self.net.config.num_register_tokens).
  - normalization: ImageNet stats (DINOv3 = web-image SSL, not CXR-specialized).

Guardrails (identical to RadDinoBackbone, sm_120 non-negotiable):
  - bf16 autocast (Blackwell-native; no GradScaler)
  - SDPA attention (FA4 NOT supported on sm_120)
  - channels_last memory layout
  - frozen (requires_grad_(False)); eval mode
  - single-card; NO DDP wrapper

Gated access: facebook/dinov3-vitl16-pretrain-lvd1689m requires the user's own
HF account to accept Meta's privacy terms before weights download. This module
is structurally complete but cannot run until access is granted.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (DINOv3_ID, DINOv3_EMBED_DIM, DINOv3_REGISTER,
                    DINOv3_PATCH, CHANNELS_LAST)


class DINOv3Backbone(nn.Module):
    """Frozen DINOv3 ViT-L/16 → 1024-d CLS embedding or pooled patch tokens.

    Forward returns pooled patch tokens [B, grid*grid, 1024] (float32) — same
    contract as RadDinoBackbone.embed_patches, so AttentionPoolProbe is reused
    with dim=1024. The CLS path (embed) is kept for the linear/MLP probe
    ablation baseline.
    """

    def __init__(self, model_id: str = DINOv3_ID,
                 channels_last: bool = CHANNELS_LAST,
                 dtype: torch.dtype = torch.bfloat16,
                 grid: int = 12):
        super().__init__()
        from transformers import AutoModel
        # sdpa = PyTorch native SDPA; FA4 unsupported on sm_120, FA2 unneeded.
        self.net = AutoModel.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        self.dtype = dtype
        self.grid = grid
        self.embed_dim = getattr(self.net.config, "hidden_size", DINOv3_EMBED_DIM)
        # Source of truth = model config; DINOv3_REGISTER is the documented fallback.
        self.num_register = int(getattr(self.net.config, "num_register_tokens",
                                        DINOv3_REGISTER))
        self.patch_size = int(getattr(self.net.config, "patch_size", DINOv3_PATCH))
        if channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)

    def _patch_offset(self) -> int:
        """Index where patch tokens begin in last_hidden_state.

        Layout: [CLS, register_0..register_{n-1}, patch_0..patch_{N-1}].
        CLS is always index 0; register tokens follow; patches start after.
        """
        return 1 + self.num_register

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,512,512] float32 on GPU → [B,1024] float32 (CLS token)."""
        x = x.to(self.dtype)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        cls = out.last_hidden_state[:, 0, :]  # [B, 1024]
        return cls.float()

    @torch.no_grad()
    def embed_patches(self, x: torch.Tensor, grid: int | None = None) -> torch.Tensor:
        """x: [B,3,512,512] float32 on GPU → [B, grid*grid, 1024] float32.

        DINOv3 ViT-L/16 @ 512 produces 32×32=1024 patch tokens (after CLS +
        4 register tokens in last_hidden_state). We adaptive-avg-pool the 32×32
        patch grid to grid×grid tokens — same pattern as RadDinoBackbone but
        with the register-aware patch offset. grid=12 (144 tokens) keeps
        lung-lobe-level locality and matches the Rad-DINO attn-pool sweet spot.
        """
        if grid is None:
            grid = self.grid
        x = x.to(self.dtype)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        off = self._patch_offset()
        seq = out.last_hidden_state[:, off:, :]        # [B, 1024, 1024] (drop CLS+reg)
        b, n, d = seq.shape
        side = int(round(n ** 0.5))                    # 32
        feat = seq.transpose(1, 2).reshape(b, d, side, side)  # [B,1024,32,32]
        pooled = F.adaptive_avg_pool2d(feat, (grid, grid))    # [B,1024,grid,grid]
        return pooled.flatten(2).transpose(1, 2).float()      # [B,grid*grid,1024]

    @torch.no_grad()
    def embed_all(self, x: torch.Tensor, grid: int | None = None
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single forward → (CLS [B,1024], patches [B, grid*grid, 1024]).

        Combines embed() and embed_patches() into ONE backbone forward so the
        extraction script does not pay the 300M-ViT forward cost twice per
        image. CLS is index 0; patches are pooled from index 1+num_register
        onward. Returns both as float32.
        """
        if grid is None:
            grid = self.grid
        x = x.to(self.dtype)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        lhs = out.last_hidden_state
        cls = lhs[:, 0, :].float()                     # [B, 1024]
        off = self._patch_offset()
        seq = lhs[:, off:, :]                           # [B, 1024, 1024]
        b, n, d = seq.shape
        side = int(round(n ** 0.5))                     # 32
        feat = seq.transpose(1, 2).reshape(b, d, side, side)
        pooled = F.adaptive_avg_pool2d(feat, (grid, grid))
        patches = pooled.flatten(2).transpose(1, 2).float()  # [B, grid*grid, 1024]
        return cls, patches

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Default forward = pooled patch tokens (feeds AttentionPoolProbe)."""
        return self.embed_patches(x)
