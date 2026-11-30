"""OFFLINE 518x518 uint8 cache for the LoRA training path (user-approved 2026-06-29).

The LoRA path runs Rad-DINO forward+backward per batch (gradients must flow),
so embeddings can't be cached. The CPU bottleneck on the full 78k set is PNG
decode (1024x1024) + aspect-resize to 518 — repeated every epoch. This script
precomputes the 518x518 uint8 result ONCE (bit-exact to prepare_for_rad_dino's
first two stages); the runtime dataset (NIHLoraCachedDataset) then only does
load + /255 + CXR norm. No augmentation on the LoRA path, so caching is safe.

CPU/IO only — does NOT touch the GPU. Resumable: existing targets are skipped
unless --force.

Output layout (cache/lora_imgs/):
  train/{stem}.png   val/{stem}.png   test/{stem}.png
  manifest.json      lora_cache.log

train/val are split patient-disjoint from official trainval (anti-leakage);
test/ is the official held-out set.

Usage:
  python scripts/data/preprocess_lora_cache.py --limit 100   # smoke test
  python scripts/data/preprocess_lora_cache.py               # full run
  python scripts/data/preprocess_lora_cache.py --split test --workers 8
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

from PIL import Image
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import LORA_CACHE_DIR, IMAGE_INDEX, RAD_DINO_INPUT
from data.preprocess import prepare_lora_cache_offline
from data.labels import (
    load_entries, assign_splits, patient_disjoint_train_val,
    build_image_index,
)


def _process_one(args: tuple) -> tuple[str, str, str | None]:
    """Worker: (name, src_path, dst_path, size) -> (name, dst, error|None)."""
    name, src_path, dst_path, size = args
    try:
        gray = prepare_lora_cache_offline(src_path, size=size)
        Image.fromarray(gray, mode="L").save(dst_path)  # lossless uint8
        return name, dst_path, None
    except Exception as e:  # corrupted / unreadable -> skip, record
        return name, src_path, f"{type(e).__name__}: {e}"


def _gather(df, image_index, split, cache_dir, size, force):
    """Build the work list for one split subdir. Skips existing unless force."""
    jobs = []
    skipped_existing = 0
    missing_src = 0
    for name in df["image"]:
        src = image_index.get(name)
        if src is None:
            missing_src += 1
            continue
        dst = cache_dir / split / f"{Path(name).stem}.png"
        if dst.exists() and not force:
            skipped_existing += 1
            continue
        jobs.append((name, src, str(dst), size))
    return jobs, skipped_existing, missing_src


def _run_split(pool, jobs, split):
    """Execute a split's jobs via the pool with progress + error tally."""
    errors = []
    t0 = time.time()
    done = 0
    for name, dst, err in pool.imap_unordered(_process_one, jobs, chunksize=32):
        done += 1
        if err is not None:
            errors.append((name, err))
        if done % 1000 == 0 or done == len(jobs):
            rate = done / max(1e-6, time.time() - t0)
            eta = (len(jobs) - done) / max(1e-6, rate)
            logger.info(f"  [{split}] {done}/{len(jobs)}  {rate:.1f} img/s  "
                  f"ETA {eta/60:.1f} min  err={len(errors)}")
    return errors


def _load_image_index():
    if not IMAGE_INDEX.exists():
        return build_image_index()
    with open(IMAGE_INDEX, "rb") as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "all"],
                    default="all")
    ap.add_argument("--workers", type=int, default=8,
                    help="CPU workers (CPU/IO only, no GPU contention)")
    ap.add_argument("--size", type=int, default=RAD_DINO_INPUT,
                    help="intermediate edge (default 518 = Rad-DINO preset)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing intermediates")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap per-split images (smoke test)")
    args = ap.parse_args()

    cache_dir = Path(LORA_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = cache_dir / "lora_cache.log"

    logger.info(f"LoRA offline cache: size={args.size} workers={args.workers} "
          f"force={args.force} limit={args.limit}")

    logger.info("Loading labels & image index...")
    df = assign_splits(load_entries())
    image_index = _load_image_index()
    logger.info(f"  rows={len(df)}  indexed={len(image_index)}")

    train_df, val_df = patient_disjoint_train_val(df)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    logger.info(f"  train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    split_dfs = {"train": train_df, "val": val_df, "test": test_df}
    wanted = ["train", "val", "test"] if args.split == "all" else [args.split]

    all_jobs = {}
    summary = {"size": args.size, "splits": {}}
    for sp in wanted:
        (cache_dir / sp).mkdir(parents=True, exist_ok=True)
        jobs, skipped, missing = _gather(split_dfs[sp], image_index, sp,
                                         cache_dir, args.size, args.force)
        all_jobs[sp] = jobs
        summary["splits"][sp] = {
            "total": len(split_dfs[sp]), "to_write": len(jobs),
            "skipped_existing": skipped, "missing_src": missing,
        }
        logger.info(f"  [{sp}] to_write={len(jobs)} skipped_existing={skipped} "
              f"missing_src={missing}")

    if args.limit:
        for sp in wanted:
            all_jobs[sp] = all_jobs[sp][:args.limit]
        logger.info(f"  --limit {args.limit}: capped each split to {args.limit} "
              f"images")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")  # Windows-safe; isolates workers
    with ctx.Pool(args.workers) as pool:
        for sp in wanted:
            jobs = all_jobs[sp]
            if not jobs:
                logger.info(f"  [{sp}] nothing to do (all exist)")
                summary["splits"][sp]["errors"] = []
                summary["splits"][sp]["n_errors"] = 0
                continue
            logger.info(f"\n=== [{sp}] writing {len(jobs)} intermediates ===")
            errors = _run_split(pool, jobs, sp)
            summary["splits"][sp]["errors"] = errors[:50]
            summary["splits"][sp]["n_errors"] = len(errors)

    summary_path = cache_dir / "manifest.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(log_path, "a") as f:
        f.write(json.dumps(summary) + "\n")

    total_err = sum(s["n_errors"] for s in summary["splits"].values())
    logger.error(f"\nDone. manifest={summary_path}  total_errors={total_err}")


if __name__ == "__main__":
    main()
