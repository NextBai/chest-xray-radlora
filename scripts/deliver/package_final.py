"""Package the FINAL Rad-DINO LoRA research deliverables into a self-contained folder.

Copies code + SOTA checkpoint (r16_all_aug_g37, TEST 0.8462) + A/B control
(ab_B_attnpool_g37) + all result JSONs + figures into a sibling folder
NIH_raddino_lora_final_YYYYMMDD, EXCLUDING rebuildable large caches (lora_imgs 12G,
raw NIH 45G+), the 8 historical ckpt tags, latest.pt, and __pycache__.

Lineage preserved (數值來自 cache/results/*.json，見 docs/results.md §4):
frozen attn-pool 0.8295 -> LoRA qv+cosine 0.8421 -> all-linear 0.8433
-> +augment 0.8458 -> grid=37 0.8462 (best in this project). NLP label ceiling
verified (corr -0.697, model-view corrected 0.9445, 6,509 suspect flips,
nlp_ceiling_verify.json) -> archived; C-path (expert labels) is the unexplored
direction.

Run after research conclusion to preserve the final state as a tidy, portable
artifact separate from the working caches.

Usage:
  python scripts/deliver/package_final.py                  # default tag + today
  python scripts/deliver/package_final.py --tag foo        # custom tag in folder name
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]

# (path relative to repo, include pattern) — directories are walked recursively.
INCLUDE = [
    ("", "infer.py"),                    # root-level single-image inference entry
    ("", ".gitignore"),
    ("src", "**/*.py"),
    ("scripts", "**/*.py"),             # all subdirs: data/train/eval/tools/deliver/archive
    ("samples", "*"),                   # inference sample images
    ("docs", "**/*"),                    # blueprints/ + adr/ subdirs (post-restructure)
    (".git", "**/*"),                    # full commit history — traceability
    ("cache/ckpt/r16_all_aug_g37", "*"),  # SOTA (TEST 0.8462)
    ("cache/ckpt/ab_B_attnpool_g37", "*"),  # A/B control (attnpool g37 winner)
    ("cache/results", "*"),              # json + eval_reproduce.npz + nlp_ceiling_verify.json
    ("cache/index", "*"),                # image_index.pkl (filename→path map)
    ("cache/figs", "*.png"),             # publication figs
]
# 註：舊版此處曾包含 (".git", "**/*") 以保留完整 commit 歷史。公開版移除——.git
# 內含作者 Email、本機遠端設定與歷史路徑，屬不應隨成果包散布的個人資訊。

# Hard-exclude even if a glob catches them (by name).
EXCLUDE_NAMES = {"latest.pt", "emergency.pt", "__pycache__"}


def collect() -> list[Path]:
    files: list[Path] = []
    for rel, pat in INCLUDE:
        base = REPO / rel
        if not base.exists():
            continue
        for p in base.glob(pat):
            if not p.is_file():
                continue
            if p.name in EXCLUDE_NAMES:
                continue
            files.append(p)
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="raddino_lora_final")
    args = ap.parse_args()

    stamp = date.today().isoformat().replace("-", "")
    out = REPO.parent / f"{args.tag}_{stamp}"

    if out.exists():
        sys.exit(f"ERROR: destination already exists: {out}")
    out.mkdir(parents=True)

    files = collect()
    if not files:
        sys.exit("ERROR: nothing to package (check INCLUDE paths).")

    total = 0
    for p in files:
        arc = p.relative_to(REPO)
        dst = out / arc
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        total += p.stat().st_size

    logger.info(f"Package folder: {out}")
    logger.info(f"  files: {len(files)}")
    logger.info(f"  size:  {total/1e6:.1f} MB")
    logger.info(f"\nExcluded: raw NIH (45G) lora_imgs (12G) 8 historical ckpt tags "
          f"latest.pt __pycache__")


if __name__ == "__main__":
    main()
