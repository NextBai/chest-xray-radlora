"""LoRA partial fine-tune of Rad-DINO + AttentionPoolProbe head (L3 refactor).

First script to UNFREEZE the backbone (via PEFT LoRA) — the only remaining
path to push past the frozen-backbone ceiling (TEST mean AUROC 0.8295, grid=12
attention-pool). Base Rad-DINO weights stay frozen; only LoRA adapters + the
head train.

2026-06-29 L3 refactor (user-directed "全面硬體效能最佳化 + 100% 信心才重跑"):
  - grad-ckpt OFF: profiling (scripts/10) showed it saves ZERO VRAM on this
    peft+Dinov2 config (6.77 GB identical on/off @ bs=16) — pure recompute
    overhead + a long-run crash suspect. Removed.
  - Offline 518x518 uint8 cache (scripts/11 + NIHLoraCachedDataset): removes
    the CPU decode+resize bottleneck (the real throttle on the full 78k set),
    bit-exact to prepare_for_rad_dino. Training approaches GPU-bound throughput.
  - Per-epoch checkpoint + --resume: LoRA adapters + head + optimizer +
    scheduler + RNG state saved every epoch. A crash (the ep4 CUDA error that
    lost ep1-3 before) now loses at most the in-progress epoch.
  - Per-epoch result JSON: best-so-far + history written every epoch, so a
    late crash still preserves all completed-epoch metrics.
  - drop_last=True + prefetch_factor=4 on the train loader.
  - CUDA-error containment: on a RuntimeError the loop saves an emergency
    checkpoint + history before exiting.

sm_120 guardrails unchanged: bf16 autocast, SDPA attention, channels_last,
single-card (NO DDP), torch.set_float32_matmul_precision("high"), NEVER
xformers.

Outputs cache/lora_{tag}.json (best-so-far, rewritten each epoch) +
cache/ckpt/{tag}/{epN.pt, best.pt, history.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import (EMBED_DIM, NUM_CLASSES, FOCAL_GAMMA, SEED,
                    NUM_WORKERS, PIN_MEMORY, PREFETCH_FACTOR, LORA_CACHE_DIR,
                    CKPT_DIR, RESULTS_DIR,
                    COMPILE_MODE, GRAD_ACCUM)
from data.labels import (load_entries, assign_splits, check_patient_leakage,
                         patient_disjoint_train_val)
from data.dataset import NIHLoraCachedDataset, NIHFeatureDataset
from models.backbone import RadDinoLoRA
from models.head import AttentionPoolProbe, GLoRIProbe, focal_loss
from eval.probe import per_class_auc

DEVICE = "cuda"
CLASSES_14 = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]


# ── checkpoint helpers ────────────────────────────────────────────────────
def _unwrap(backbone):
    """Unwrap a torch.compile'd module to reach the original PEFT model.

    torch.compile returns an OptimizedModule whose ._orig_mod is the original;
    .net (the PEFT Dinov2Model) is only reachable through that inner object.
    No-op in eager mode (no _orig_mod attr).
    """
    return getattr(backbone, "_orig_mod", backbone)


def _lora_state_dict(backbone: RadDinoLoRA) -> dict:
    """Trainable LoRA adapter weights only (~2 MB, not the 86 M frozen base)."""
    net = _unwrap(backbone).net
    return {k: v.detach().cpu().clone()
            for k, v in net.state_dict().items() if "lora_" in k}


def _load_lora(backbone: RadDinoLoRA, sd: dict) -> None:
    _unwrap(backbone).net.load_state_dict(sd, strict=False)  # base already loaded


def save_checkpoint(path: Path, *, backbone, head, opt, scheduler,
                    epoch: int, extra: dict) -> None:
    """Full resume state: LoRA + head + optimizer + scheduler + RNG + extra.

    RNG states are serialized as raw bytes (not tensors) so the torch.save ->
    torch.load round-trip + map_location cannot move or retyped them —
    torch 2.11's set_rng_state rejects anything that isn't a fresh CPU ByteTensor.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rng_torch = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state()
    torch.save({
        "lora_sd": _lora_state_dict(backbone),
        "head_sd": {k: v.detach().cpu().clone()
                    for k, v in _unwrap(head).state_dict().items()},
        "opt_sd": opt.state_dict(),
        "sched_sd": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "rng_torch_bytes": bytes(rng_torch.cpu().byte().numpy().tobytes()),
        "rng_cuda_bytes": bytes(rng_cuda.cpu().byte().numpy().tobytes()),
        "rng_torch_shape": tuple(rng_torch.shape),
        "rng_cuda_shape": tuple(rng_cuda.shape),
        "extra": extra,
    }, path)


def load_checkpoint(path: Path, *, backbone, head, opt, scheduler,
                    restore_rng: bool = False) -> dict:
    """Restore model/opt/scheduler (and optionally RNG) state.

    restore_rng defaults False because the two callers have different needs:
    the test-eval path only needs the weights (RNG is irrelevant to inference),
    while --resume needs full reproducibility. RNG restore is fiddly after a
    torch.save/load round-trip (the state can land on the wrong device), so it
    is opt-in and guarded.
    """
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    _load_lora(backbone, ck["lora_sd"])
    _unwrap(head).load_state_dict(ck["head_sd"])
    opt.load_state_dict(ck["opt_sd"])
    if scheduler is not None and ck["sched_sd"] is not None:
        scheduler.load_state_dict(ck["sched_sd"])
    if restore_rng:
        # Rebuild ByteTensors from the serialized bytes so the state is a fresh
        # CPU uint8 tensor — exactly what set_rng_state expects. (Storing the
        # tensor directly broke under torch 2.11's load + map_location.)
        rt = torch.frombuffer(
            bytearray(ck["rng_torch_bytes"]), dtype=torch.uint8
        ).reshape(ck["rng_torch_shape"])
        torch.set_rng_state(rt)
        rc = torch.frombuffer(
            bytearray(ck["rng_cuda_bytes"]), dtype=torch.uint8
        ).reshape(ck["rng_cuda_shape"])
        torch.cuda.set_rng_state(rc)
    return ck


def _score(backbone, head, loader, *, compile_on: bool = False) -> np.ndarray:
    """Run backbone+head over a loader, return sigmoid probs [N,14].

    inference_mode (vs no_grad) is the skill-recommended eval context: it
    disables both autograd and version counting, so view/clone tracking is
    skipped — marginally faster and lower-memory on the eval path.
    """
    backbone.eval()
    head.eval()
    out = []
    with torch.inference_mode():
        for x, _, _ in loader:
            if compile_on:
                torch.compiler.cudagraph_mark_step_begin()
            x = x.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                feats = backbone(x)
                logits = head(feats.float())
            out.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _labels_for(ds) -> np.ndarray:
    """Collect [N,14] multi-hot labels from a dataset (in order)."""
    return np.concatenate([ds[i][1].numpy()[None, :] for i in range(len(ds))], axis=0)


def _build_dataset(df, split: str, use_cache: bool, image_index,
                   targets: np.ndarray | None = None,
                   augment: bool = False):
    """Cached 518x518 uint8 path (default) or raw-PNG fallback.

    `targets` (Rank 2 teacher-corrected multi-hot [N,14]) applies to the TRAIN
    split only when --corrected_targets is set; val/test always use original NLP
    labels (correction is a training-time data trick, not an eval change).
    `augment` applies to the TRAIN split only (--augment); val/test stay
    augment=False so their embeddings remain bit-exact to the frozen baseline.
    The raw-PNG fallback (NIHFeatureDataset) does not support runtime aug — it
    is a debug-only path; --augment is silently ignored there.
    """
    if use_cache:
        return NIHLoraCachedDataset(df, split=split, targets=targets,
                                    augment=augment)
    return NIHFeatureDataset(df, image_index, clahe=False, lung_mask=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--target", choices=["qv", "all"], default="qv")
    ap.add_argument("--head", choices=["attnpool", "glori"], default="attnpool",
                    help="downstream head: attnpool (1 shared query, the 0.8458 "
                         "baseline) or glori (14 disease-specific queries, GLoRI-"
                         "style IEEE TMI 2025). glori targets the four diffuse-"
                         "opacity weak classes via per-class spatial attention.")
    ap.add_argument("--grid", type=int, default=37,
                    help="patch-token grid (grid^2 tokens). 37=1369 tokens (full "
                         "Rad-DINO patch res, NEW DEFAULT — A/B showed +0.0004 over "
                         "g12 at zero cost, pool was a frozen-cache legacy). 12=144 "
                         "tokens (legacy frozen-cache path).")
    ap.add_argument("--schedule", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="enable grad-ckpt (OFF by default — saves 0 VRAM here)")
    ap.add_argument("--compile", action="store_true",
                    help=f"torch.compile backbone+head (mode={COMPILE_MODE}); "
                    f"OFF by default. PEFT+Dinov2+sm_120+Windows is unverified — "
                    f"on failure the run falls back to eager and records it.")
    ap.add_argument("--grad_accum", type=int, default=GRAD_ACCUM,
                    help="gradient accumulation steps (effective batch = batch*accum)")
    ap.add_argument("--no-cache", action="store_true",
                    help="read raw PNGs instead of the 518x518 uint8 cache")
    ap.add_argument("--soft_targets", action="store_true",
                    help="load cache/soft_targets_train.npy (Rank 2 teacher soft-"
                         "label mix) for the TRAIN split; val/test keep NLP labels. "
                         "focal_loss auto-routes to the soft-target branch.")
    ap.add_argument("--augment", action="store_true",
                    help="runtime safe_augment (±15°/gamma/brightness, no v-flip) "
                         "on the TRAIN split only. LoRA path was aug-free before — "
                         "this is the new regularization lever to push past 0.8433. "
                         "val/test stay bit-exact to the frozen baseline. OFF by "
                         "default to protect 0.8433; combine with --target all "
                         "--schedule cosine for the production config.")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint in --ckpt-dir")
    ap.add_argument("--tag", type=str, default=None, help="output filename tag")
    ap.add_argument("--limit", type=int, default=None, help="smoke test cap per split")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True  # fixed 518² → autotune patch_embed conv

    tag = args.tag if args.tag else (
        f"r{args.lora_r}_{args.target}_{args.schedule}_{args.head}_g{args.grid}")
    ckpt_dir = CKPT_DIR / tag
    history_path = ckpt_dir / "history.json"
    out_path = RESULTS_DIR / f"lora_{tag}.json"

    use_cache = not args.no_cache
    if use_cache:
        # Verify the cache exists for at least one split before committing.
        for sp in ("train", "val", "test"):
            d = LORA_CACHE_DIR / sp
            if not d.exists() or not any(d.glob("*.png")):
                logger.error(f"ERROR: LoRA cache missing/empty at {d}.\n"
                      f"  Run first: python scripts/data/preprocess_lora_cache.py "
                      f"--split {sp}\n  Or pass --no-cache to read raw PNGs.")
                sys.exit(2)

    logger.info("Loading labels & image index...")
    df = assign_splits(load_entries())
    logger.info(f"  patient leakage check: {check_patient_leakage(df)}")
    image_index = None if use_cache else _load_image_index()

    train_df, val_df = patient_disjoint_train_val(df)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.limit:
        train_df = train_df.head(args.limit)
        val_df = val_df.head(args.limit)
        test_df = test_df.head(args.limit)
    logger.info(f"  train={len(train_df)} val={len(val_df)} test={len(test_df)}  "
          f"cache={use_cache}")

    # ── soft targets (Rank 2 teacher soft-label mix, train split only) ───────
    corrected_targets = None
    if args.soft_targets:
        ct_path = RESULTS_DIR / "soft_targets_train.npy"
        if not ct_path.exists():
            sys.exit(f"ERROR: --soft_targets set but {ct_path} missing.\n"
                     f"  Run first: python scripts/archive/teacher_correct.py")
        ct = np.load(ct_path)
        if ct.shape[0] != len(train_df):
            sys.exit(f"ERROR: soft targets rows {ct.shape[0]} != train rows "
                     f"{len(train_df)}. Re-run 19_teacher_correct.py (train split "
                     f"changed).")
        corrected_targets = ct.astype(np.float32)
        logger.info(f"  soft_targets: loaded {ct.shape} (Rank 2 teacher soft-label, "
              f"train only)")

    train_ds = _build_dataset(train_df, "train", use_cache, image_index,
                              targets=corrected_targets, augment=args.augment)
    val_ds = _build_dataset(val_df, "val", use_cache, image_index)
    test_ds = _build_dataset(test_df, "test", use_cache, image_index)
    pf = PREFETCH_FACTOR if args.workers > 0 else None
    pw = (args.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.batch, num_workers=args.workers,
                          pin_memory=PIN_MEMORY, shuffle=True, drop_last=True,
                          persistent_workers=pw, prefetch_factor=pf)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers,
                        pin_memory=PIN_MEMORY, shuffle=False, drop_last=False,
                        persistent_workers=pw, prefetch_factor=pf)
    test_dl = DataLoader(test_ds, batch_size=args.batch, num_workers=args.workers,
                         pin_memory=PIN_MEMORY, shuffle=False, drop_last=False,
                         persistent_workers=pw, prefetch_factor=pf)

    logger.info(f"Building Rad-DINO LoRA (bf16, SDPA, grad_ckpt={args.grad_ckpt}) "
          f"+ {args.head} head (grid={args.grid}, {args.grid*args.grid} tokens)...")
    backbone = RadDinoLoRA(grid=args.grid, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                           target_modules=args.target,
                           grad_ckpt=args.grad_ckpt).to(DEVICE)
    if args.head == "glori":
        head = GLoRIProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                          hidden=512, dropout=0.4).to(DEVICE)
    else:
        head = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                                  hidden=512, dropout=0.4).to(DEVICE)
    logger.info(f"  target={args.target} r={args.lora_r} alpha={args.lora_alpha} "
          f"schedule={args.schedule} head={args.head} grid={args.grid}")
    # Snapshot trainable params BEFORE torch.compile — compile wraps the module
    # and dynamo intercepts parameter iteration (callable params() trips a
    # "does not support len()" TypeError post-compile). Cache once, reuse.
    backbone_trainable = backbone.trainable_params()
    head_trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    logger.info(f"  backbone trainable params: {backbone_trainable:,}")
    logger.info(f"  head params: {head_trainable:,}")

    # ── torch.compile toggle (full model: backbone + head) ───────────────────
    # OFF by default to protect the 0.8433 baseline. PEFT LoRA + Dinov2 +
    # Windows triton 3.7.1 + sm_120 is an unverified combination, so a failure
    # is caught and the run continues in eager mode (recorded in the result JSON).
    compile_status = "off"
    if args.compile:
        try:
            backbone = torch.compile(backbone, mode=COMPILE_MODE)
            head = torch.compile(head, mode=COMPILE_MODE)
            compile_status = f"on({COMPILE_MODE})"
            logger.info(f"  torch.compile: {compile_status} (backbone+head)")
        except Exception as e:
            compile_status = f"failed:{type(e).__name__}"
            logger.info(f"  torch.compile FAILED -> eager fallback: {e}")
    else:
        logger.info(f"  torch.compile: off (use --compile to enable)")

    params = [p for p in backbone.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    scheduler = None
    if args.schedule == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        # Scheduler steps on optimizer steps, not micro-batches. With grad_accum,
        # optimizer steps per epoch = len(train_dl) // accum.
        accum = max(1, args.grad_accum)
        opt_steps_per_epoch = max(1, len(train_dl) // accum)
        total_steps = opt_steps_per_epoch * args.epochs
        warmup = max(1, int(total_steps * args.warmup_frac))
        scheduler = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    # ── resume ─────────────────────────────────────────────────────────────
    start_ep = 0
    best = {"auc": -1.0, "ep": -1}
    history: list[dict] = []
    if args.resume and (ckpt_dir / "latest.pt").exists():
        logger.info(f"Resuming from {ckpt_dir / 'latest.pt'}")
        ck = load_checkpoint(ckpt_dir / "latest.pt", backbone=backbone, head=head,
                             opt=opt, scheduler=scheduler, restore_rng=True)
        start_ep = ck["epoch"] + 1
        best = ck["extra"].get("best", best)
        history = ck["extra"].get("history", history)
        logger.info(f"  resumed at epoch {start_ep}  best so far: val={best['auc']:.4f} "
              f"@ ep{best['ep']}")
    elif args.resume:
        logger.info(f"  --resume set but no checkpoint at {ckpt_dir / 'latest.pt'}; "
              f"starting fresh.")

    baseline = 0.8378  # current best (qv)
    logger.info(f"\nBaseline (best LoRA so far): {baseline:.4f}")
    logger.info(f"Training LoRA for epochs {start_ep}..{args.epochs} (bs={args.batch}, "
          f"grad_accum={args.grad_accum} effective_bs={args.batch*args.grad_accum}, "
          f"lr={args.lr}, wd={args.wd}, target={args.target}, "
          f"grad_ckpt={args.grad_ckpt}, compile={compile_status})...\n")

    val_y = _labels_for(val_ds)
    test_y = _labels_for(test_ds)

    def _write_history_json():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "best": best, "history": history,
                       "config": {"r": args.lora_r, "alpha": args.lora_alpha,
                                  "target": args.target, "head": args.head,
                                  "grid": args.grid, "schedule": args.schedule,
                                  "grad_ckpt": args.grad_ckpt, "cache": use_cache,
                                  "augment": args.augment,
                                  "lr": args.lr, "wd": args.wd, "batch": args.batch,
                                  "epochs": args.epochs}}, f, indent=2,
                      ensure_ascii=False)

    try:
        for ep in range(start_ep, args.epochs):
            backbone.train()
            head.train()
            ep_t = time.time()
            nb = 0
            loss_sum = 0.0
            accum = max(1, args.grad_accum)
            opt.zero_grad(set_to_none=True)
            for i, (x, y, _) in enumerate(train_dl):
                # Mark step boundary for torch.compile CUDA Graphs (no-op in
                # eager). Without this, the attention head's LayerNorm trips
                # "accessing tensor output of CUDAGraphs that has been overwritten".
                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True).float()
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    feats = backbone(x)
                    logits = head(feats.float())
                    loss = focal_loss(logits, y, gamma=FOCAL_GAMMA)
                # Gradient accumulation: scale loss by 1/accum and step every
                # accum micro-batches -> effective batch = batch * accum.
                (loss / accum).backward()
                if (i + 1) % accum == 0:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                loss_sum += loss.item()
                nb += 1
                if (i + 1) % 200 == 0:
                    rate = (i + 1) * args.batch / max(1e-6, time.time() - ep_t)
                    logger.info(f"    ep{ep} batch {i+1}/{len(train_dl)} "
                          f"loss {loss_sum/nb:.4f} {rate:.1f} img/s "
                          f"VRAM {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
            # Residual tail step: flush any dangling accumulated grads from a
            # final partial-accum group (drop_last=True makes len%accum!=0 possible).
            if nb % accum != 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

            val_probs = _score(backbone, head, val_dl, compile_on=args.compile)
            _, val_mean = per_class_auc(val_y, val_probs)
            improved = val_mean > best["auc"]
            if improved:
                best = {"auc": val_mean, "ep": ep}
                save_checkpoint(ckpt_dir / "best.pt", backbone=backbone, head=head,
                                opt=opt, scheduler=scheduler, epoch=ep,
                                extra={"best": best, "history": history})
            logger.info(f"  ep{ep}  train_loss {loss_sum/max(1,nb):.4f}  val {val_mean:.4f}  "
                  f"(best {best['auc']:.4f}@ep{best['ep']})  {time.time()-ep_t:.0f}s"
                  f"{'  *' if improved else ''}")

            history.append({"epoch": ep, "train_loss": round(loss_sum / max(1, nb), 4),
                            "val_mean_auc": round(val_mean, 4),
                            "elapsed_sec": round(time.time() - ep_t, 1)})

            # Per-epoch checkpoint + result JSON (crash-safe: loses ≤ in-progress ep)
            save_checkpoint(ckpt_dir / "latest.pt", backbone=backbone, head=head,
                            opt=opt, scheduler=scheduler, epoch=ep,
                            extra={"best": best, "history": history})
            _write_history_json()
            _write_best_so_far_json(out_path, tag, args, baseline, best, history,
                                    backbone=backbone,
                                    backbone_trainable=backbone_trainable,
                                    final=False,
                                    compile_status=compile_status)

    except RuntimeError as e:
        # CUDA errors (the ep4 c10_cuda crash) surface as RuntimeError. Save an
        # emergency checkpoint so the run can resume, then exit cleanly.
        logger.error(f"\n[FATAL] RuntimeError at epoch {ep}: {type(e).__name__}: {e}")
        traceback.print_exc()
        try:
            save_checkpoint(ckpt_dir / "emergency.pt", backbone=backbone, head=head,
                            opt=opt, scheduler=scheduler, epoch=ep,
                            extra={"best": best, "history": history,
                                   "error": f"{type(e).__name__}: {str(e)[:300]}"})
            _write_history_json()
            _write_best_so_far_json(out_path, tag, args, baseline, best, history,
                                    backbone=backbone,
                                    backbone_trainable=backbone_trainable,
                                    final=False,
                                    compile_status=compile_status,
                                    error=str(e)[:300])
            logger.info(f"  emergency checkpoint saved: {ckpt_dir / 'emergency.pt'}")
            logger.info(f"  resume with: python scripts/train/train_lora.py --resume --tag {tag}")
        except Exception:
            logger.info("  (failed to save emergency checkpoint)")
        sys.exit(1)

    # ── restore best, eval on test ─────────────────────────────────────────
    if best["ep"] >= 0 and (ckpt_dir / "best.pt").exists():
        ck = load_checkpoint(ckpt_dir / "best.pt", backbone=backbone, head=head,
                             opt=opt, scheduler=scheduler, restore_rng=False)
        logger.info(f"Restored best @ ep{best['ep']} (val {best['auc']:.4f}) for test eval.")
    test_probs = _score(backbone, head, test_dl, compile_on=args.compile)
    per, test_mean = per_class_auc(test_y, test_probs)

    per_class = {CLASSES_14[c]: (None if np.isnan(per[c]) else float(per[c]))
                 for c in range(len(CLASSES_14))}
    _write_best_so_far_json(out_path, tag, args, baseline, best, history,
                            backbone=backbone,
                            backbone_trainable=backbone_trainable,
                            final=True,
                            compile_status=compile_status,
                            test_mean=test_mean,
                            per_class=per_class, elapsed=round(time.time() - t0, 1))
    _write_history_json()

    logger.info(f"\n=== LoRA ({tag}) vs baselines (test mean AUROC) ===")
    logger.info(f"  frozen attn-pool g12  0.8295")
    logger.info(f"  lora qv (prior best)  0.8378")
    logger.info(f"  lora {tag:16s} {test_mean:.4f}  (Δ vs qv {test_mean-0.8378:+.4f})")
    logger.info(f"  val best {best['auc']:.4f} @ ep{best['ep']}")
    logger.info(f"Saved: {out_path}")
    logger.info(f"Checkpoints: {ckpt_dir}")


def _write_best_so_far_json(out_path: Path, tag: str, args, baseline: float,
                            best: dict, history: list, *, backbone=None,
                            backbone_trainable: int | None = None,
                            final: bool, compile_status: str = "off",
                            test_mean: float | None = None,
                            per_class: dict | None = None, elapsed: float | None = None,
                            error: str | None = None) -> None:
    """Rewrite the result JSON each epoch (crash-safe) + final."""
    out = {"method": "lora_partial_ft",
           "status": "final" if final else "in_progress",
           "config": {"r": args.lora_r, "alpha": args.lora_alpha,
                      "target": args.target, "head": args.head, "grid": args.grid,
                      "schedule": args.schedule,
                      "dropout": 0.1, "lr": args.lr, "wd": args.wd,
                      "epochs": args.epochs, "batch": args.batch,
                      "grad_accum": args.grad_accum,
                      "effective_batch": args.batch * args.grad_accum,
                      "grad_ckpt": args.grad_ckpt, "cache": not args.no_cache,
                      "augment": args.augment, "compile": compile_status},
           "backbone_trainable_params": (backbone_trainable if backbone_trainable is not None
                                         else (backbone.trainable_params() if backbone else None)),
           "val_mean_auc": best["auc"], "best_epoch": best["ep"],
           "baseline_frozen_auc": 0.8295, "baseline_lora_qv_auc": baseline,
           "history": history}
    if test_mean is not None:
        out["test_mean_auc"] = test_mean
        out["delta_vs_frozen"] = round(test_mean - 0.8295, 4)
        out["delta_vs_lora_qv"] = round(test_mean - baseline, 4)
    if per_class is not None:
        out["per_class_auc"] = per_class
    if elapsed is not None:
        out["elapsed_sec"] = elapsed
    if error is not None:
        out["error"] = error
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


def _load_image_index():
    from data.labels import build_image_index
    return build_image_index()


if __name__ == "__main__":
    main()
