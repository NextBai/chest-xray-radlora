"""Rad-DINO frozen feature extractor (RTX 5090 Blackwell sm_120).

Guardrails applied:
  - bf16 autocast (Blackwell-native; no GradScaler)
  - SDPA attention via attn_implementation="sdpa" (FA4 NOT supported on sm_120)
  - channels_last memory layout (patch-embed conv2d benefits)
  - frozen (requires_grad_(False)); eval mode
  - single-card; NO DDP wrapper

Output: CLS-token embedding, 768-d (matches Rad-DINO linear-probe protocol).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import logging

logger = logging.getLogger(__name__)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAD_DINO_ID, EMBED_DIM, CHANNELS_LAST


def _resolve_cache_dir() -> str | None:
    """Determine HF cache directory for Rad-DINO weights.

    Priority:
      1. CXR_RAD_DINO_LOCAL env var (explicit override)
      2. <REPO>/cache/models/rad-dino/ (local offline copy)
      3. None (use default HF cache)
    """
    env_override = os.environ.get("CXR_RAD_DINO_LOCAL")
    if env_override and Path(env_override).is_dir():
        return env_override
    local_cache = Path(__file__).resolve().parent.parent.parent / "cache" / "models" / "rad-dino"
    if local_cache.is_dir():
        return str(local_cache)
    return None


def _load_pretrained(model_id: str, **kwargs):
    """Load pretrained model with offline-first fallback.

    Tries local cache first, then falls back to HF download.
    Raises a clear error if neither works.
    """
    from transformers import AutoModel
    cache_dir = _resolve_cache_dir()
    try:
        if cache_dir:
            return AutoModel.from_pretrained(
                model_id, cache_dir=cache_dir, local_files_only=True, **kwargs
            )
        return AutoModel.from_pretrained(model_id, **kwargs)
    except OSError as e:
        if cache_dir:
            # Local cache hit but corrupt/incomplete; try online
            logger.info(f"[backbone] local cache at {cache_dir} failed, trying HF download...")
        else:
            logger.info(f"[backbone] no local cache found, attempting HF download of {model_id}...")
        try:
            return AutoModel.from_pretrained(model_id, **kwargs)
        except OSError:
            raise OSError(
                f"Cannot load {model_id}. Searched: local_files_only={cache_dir is not None}, "
                f"cache_dir={cache_dir}. "
                f"Set CXR_RAD_DINO_LOCAL=/path/to/model or pre-download to "
                f"cache/models/rad-dino/."
            ) from e


class RadDinoBackbone(nn.Module):
    """Frozen Rad-DINO ViT-B/14 → 768-d CLS embedding."""

    def __init__(self, model_id: str = RAD_DINO_ID,
                 channels_last: bool = CHANNELS_LAST,
                 dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        # sdpa = PyTorch native SDPA; FA4 unsupported on sm_120, FA2 unneeded.
        self.net = _load_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        self.dtype = dtype
        self.embed_dim = getattr(self.net.config, "hidden_size", EMBED_DIM)
        if channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,518,518] float32 on GPU → [B,768] float32 (CLS token)."""
        x = x.to(self.dtype)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        cls = out.last_hidden_state[:, 0, :]  # [B,768]
        return cls.float()

    @torch.no_grad()
    def embed_patches(self, x: torch.Tensor, grid: int = 12) -> torch.Tensor:
        """x: [B,3,518,518] float32 on GPU → [B, grid*grid, 768] float32.

        Rad-DINO ViT-B/14 @ 518 produces 37x37=1369 patch tokens (index 1..1369
        of last_hidden_state; index 0 is CLS). To make caching tractable
        (1369*768*2B*112120 ≈ 235 GB) and fit training in RAM, we
        adaptive-avg-pool the 37x37 patch grid to grid x grid tokens.
        grid=12 (144 tokens) ~3x3 patch blocks per token — keeps lung-lobe-level
        locality while shrinking cache ~9x (~25 GB). Backbone stays frozen.
        """
        x = x.to(self.dtype)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        seq = out.last_hidden_state[:, 1:, :]        # [B,1369,768]
        b, n, d = seq.shape
        side = int(round(n ** 0.5))                  # 37
        feat = seq.transpose(1, 2).reshape(b, d, side, side)  # [B,768,37,37]
        pooled = F.adaptive_avg_pool2d(feat, (grid, grid))    # [B,768,grid,grid]
        return pooled.flatten(2).transpose(1, 2).float()      # [B,grid*grid,768]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


class RadDinoLoRA(nn.Module):
    """Rad-DINO ViT-B/14 with PEFT LoRA adapters (partial fine-tune).

    Same backbone + sm_120 guardrails as RadDinoBackbone, but the attention
    query/value projections are augmented with trainable low-rank adapters
    (PEFT LoRA) so the encoder is *partially* unfrozen — the only remaining
    path to push past the frozen-backbone ceiling (TEST 0.8295). Base weights
    stay frozen; only LoRA matrices + the downstream head train.

    Forward returns pooled patch tokens [B, grid*grid, 768] (float32) — same
    shape the AttentionPoolProbe head expects — so the head is reused unchanged.
    Gradients must flow through the encoder, so no @torch.no_grad here.

    Guardrails:
      - bf16 autocast, SDPA attention, channels_last (unchanged)
      - gradient_checkpointing_enable() to fit 518x518 backprop in 32 GB
      - single-card, NO DDP
    """

    def __init__(self, model_id: str = RAD_DINO_ID,
                 channels_last: bool = CHANNELS_LAST,
                 dtype: torch.dtype = torch.bfloat16,
                 lora_r: int = 16, lora_alpha: int = 16,
                 lora_dropout: float = 0.1, grid: int = 12,
                 target_modules: object = ("query", "value"),
                 grad_ckpt: bool = True):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        self.net = _load_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        if channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)

        # Freeze every base weight BEFORE injecting LoRA; get_peft_model then
        # adds trainable low-rank A/B matrices on the target projections only.
        for p in self.net.parameters():
            p.requires_grad_(False)

        # target_modules: "qv" baseline (query,value) or "all" (all nn.Linear,
        # i.e. q,k,v,o_proj,fc1,fc2) per Unsloth/medical-VLM best practice.
        if isinstance(target_modules, str):
            if target_modules in ("qv", "q_v"):
                target = ["query", "value"]
            elif target_modules in ("all", "all-linear"):
                target = "all-linear"
            else:
                target = target_modules
        else:
            target = list(target_modules)

        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.net = get_peft_model(self.net, cfg)
        # grad-ckpt is an OOM mitigation. On RTX 5090 (32 GB) the LoRA path
        # uses only ~2.5 GB at bs=16, so grad-ckpt's activation recompute is
        # pure overhead (~2x slowdown) AND a long-run crash suspect on sm_120 +
        # torch 2.11. Default OFF when VRAM allows; toggle for profiling.
        # use_reentrant=False is the modern default (PEFT + non-QLoRA).
        self.grad_ckpt = bool(grad_ckpt)
        if self.grad_ckpt:
            try:
                self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except (TypeError, AttributeError):
                self.net.gradient_checkpointing_enable()

        self.dtype = dtype
        self.embed_dim = getattr(self.net.config, "hidden_size", EMBED_DIM)
        self.grid = grid
        self.channels_last = channels_last

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,518,518] float32 on GPU → [B, grid*grid, 768] float32.

        Patches are pooled exactly as in RadDinoBackbone.embed_patches so the
        AttentionPoolProbe head is reused without change. Gradients flow
        through the LoRA-augmented attention; the rest of the backbone is
        frozen, with activations recomputed by gradient checkpointing.
        """
        x = x.to(self.dtype)
        if self.channels_last:
            x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype):
            out = self.net(pixel_values=x)
        seq = out.last_hidden_state[:, 1:, :]        # [B,1369,768] (drop CLS)
        b, n, d = seq.shape
        side = int(round(n ** 0.5))                  # 37
        feat = seq.transpose(1, 2).reshape(b, d, side, side)
        pooled = F.adaptive_avg_pool2d(feat, (self.grid, self.grid))
        return pooled.flatten(2).transpose(1, 2).float()   # [B,grid*grid,768]
