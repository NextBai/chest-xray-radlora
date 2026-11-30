"""VRAM / throughput profiler for the LoRA training path (user-directed 2026-06-29).

The LoRA crash (ep4, CUDA error, VRAM stable at 2.5 GB) plus the fact that
grad-checkpointing is an OOM mitigation we don't need (2.5/32 GB) means the
biggest efficiency + stability lever is: turn grad-ckpt OFF and raise batch
size. But turning grad-ckpt off retains all activations → VRAM rises. This
script measures the actual peak VRAM and img/s for each (batch_size × grad_ckpt)
combo on the REAL code path (RadDinoLoRA + AttentionPoolProbe + focal_loss +
NIHFeatureDataset), so the final training config is chosen from data, not
guesses.

Methodology:
  - Reuse a fixed 256-image subset (repeated to fill N_WARM+N_MEASURE batches).
  - Per (bs, grad_ckpt): build a fresh model, run N_WARM warmup + N_MEASURE
    timed train steps (forward + backward + optimizer step), record
    torch.cuda.max_memory_allocated and img/s.
  - reset_peak_memory_stats + empty_cache between combos so each is clean.

Output: cache/vram_profile.json + a printed table.

Usage:
  python scripts/tools/profile_vram.py
  python scripts/tools/profile_vram.py --batches 16 32 48 64 --grad-ckpt off on
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import RESULTS_DIR, EMBED_DIM, NUM_CLASSES, FOCAL_GAMMA, SEED, PIN_MEMORY
from data.labels import load_entries, assign_splits, build_image_index, patient_disjoint_train_val
from data.dataset import NIHFeatureDataset
from models.backbone import RadDinoLoRA
from models.head import AttentionPoolProbe, focal_loss

DEVICE = "cuda"
GRID = 12
N_WARM = 3      # warmup steps (compile/allocator warm-up), not timed
N_MEASURE = 8   # timed steps


def _free():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _profile_combo(batch_size: int, grad_ckpt: bool, ds_pool, n_pool_batches: int) -> dict:
    """Build fresh model, run N_WARM+N_MEASURE train steps, return VRAM + img/s."""
    _free()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")

    backbone = RadDinoLoRA(grid=GRID, lora_r=16, lora_alpha=16,
                           target_modules="qv", grad_ckpt=grad_ckpt).to(DEVICE)
    head = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                              hidden=512, dropout=0.4).to(DEVICE)
    params = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

    dl = DataLoader(ds_pool, batch_size=batch_size, num_workers=4,
                    pin_memory=PIN_MEMORY, shuffle=True, drop_last=True,
                    persistent_workers=True, prefetch_factor=4)
    it = iter(dl)

    # Warmup (not timed; lets allocator + cuDNN settle)
    for _ in range(N_WARM):
        x, y, _ = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True).float()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            feats = backbone(x)
            logits = head(feats.float())
            loss = focal_loss(logits, y, gamma=FOCAL_GAMMA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    _free_mark = time.time()
    n_imgs = 0
    for _ in range(N_MEASURE):
        x, y, _ = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True).float()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            feats = backbone(x)
            logits = head(feats.float())
            loss = focal_loss(logits, y, gamma=FOCAL_GAMMA)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n_imgs += x.shape[0]
    torch.cuda.synchronize()
    elapsed = time.time() - _free_mark
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    img_s = n_imgs / max(1e-6, elapsed)

    # Teardown
    del backbone, head, opt, dl, it
    _free()
    return {"batch": batch_size, "grad_ckpt": grad_ckpt,
            "peak_vram_gb": round(peak_vram, 2),
            "img_s": round(img_s, 1),
            "step_ms": round(elapsed / N_MEASURE * 1000, 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[16, 32, 48, 64])
    ap.add_argument("--grad-ckpt", choices=["on", "off"], nargs="+", default=["off", "on"])
    ap.add_argument("--pool", type=int, default=256, help="subset size for the profiling pool")
    args = ap.parse_args()

    logger.info("Loading labels & image index...")
    df = assign_splits(load_entries())
    train_df, _ = patient_disjoint_train_val(df)
    train_df = train_df.head(args.pool).reset_index(drop=True)
    image_index = build_image_index()
    logger.info(f"  pool: {len(train_df)} images")

    # Repeat the pool so the iterator never runs dry during N_WARM+N_MEASURE
    # steps at the largest batch size.
    reps = max(1, (max(args.batches) * (N_WARM + N_MEASURE) // len(train_df)) + 2)
    ds_pool = torch.utils.data.ConcatDataset([NIHFeatureDataset(
        train_df, image_index, clahe=False, lung_mask=False)] * reps)
    logger.info(f"  pool repeated {reps}x -> {len(ds_pool)} items")

    results = []
    for gc_flag in args.grad_ckpt:
        gck = (gc_flag == "on")
        for bs in args.batches:
            logger.info(f"\n--- bs={bs}  grad_ckpt={gc_flag} ---")
            try:
                r = _profile_combo(bs, gck, ds_pool, len(ds_pool))
                logger.info(f"  peak VRAM {r['peak_vram_gb']:.2f} GB | "
                      f"{r['img_s']:.1f} img/s | {r['step_ms']:.0f} ms/step")
                results.append(r)
            except torch.cuda.OutOfMemoryError as e:
                logger.info(f"  OOM — skipping (bs={bs}, grad_ckpt={gc_flag}): {str(e)[:120]}")
                _free()
                results.append({"batch": bs, "grad_ckpt": gck, "peak_vram_gb": None,
                                "img_s": None, "step_ms": None, "oom": True})

    # Sort + print final table
    results.sort(key=lambda r: (str(r.get("grad_ckpt")), r["batch"]))
    logger.info("\n=== VRAM / throughput profile (RTX 5090, bf16, SDPA) ===")
    logger.info(f"{'grad_ckpt':>9} {'bs':>4} {'VRAM(GB)':>9} {'img/s':>7} {'ms/step':>8}")
    for r in results:
        v = f"{r['peak_vram_gb']:.2f}" if r.get("peak_vram_gb") else "OOM"
        s = f"{r['img_s']:.1f}" if r.get("img_s") else "-"
        m = f"{r['step_ms']:.0f}" if r.get("step_ms") else "-"
        logger.info(f"{'on' if r['grad_ckpt'] else 'off':>9} {r['batch']:>4} {v:>9} {s:>7} {m:>8}")

    out = {"device": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "n_warm": N_WARM, "n_measure": N_MEASURE, "results": results}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "vram_profile.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
