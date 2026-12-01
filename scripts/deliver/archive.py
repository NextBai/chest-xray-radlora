"""Archive the Rad-DINO LoRA phase deliverables before a new research direction.

Bundles code + models + results + figures into a single zip, EXCLUDING the
rebuildable large caches (features 24G, dinov3_features 32G, lora_imgs 12G,
NIH data 45G) and redundant latest.pt. The archive is self-contained enough
to reproduce 0.8433 and all figures from best.pt + code.

Run before pivoting to a new research direction to avoid contaminating the
prior phase's artifacts.

Usage:
  python scripts/deliver/archive.py                  # default tag + today
  python scripts/deliver/archive.py --tag foo        # custom tag in filename
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]

# (path relative to repo, include pattern) — directories are walked.
INCLUDE = [
    ("src", "**/*.py"),
    ("scripts", "**/*.py"),             # 遞迴：data/train/eval/tools/deliver 子目錄
    ("docs", "**/*"),                   # .mmd + .md（含 adr/、blueprints/）
    ("cache/ckpt/r16_all_cosine", "best.pt"),
    ("cache/ckpt/r16_all_cosine", "history.json"),
    ("cache/ckpt/r16_qv_cosine", "best.pt"),
    ("cache/ckpt/r16_qv_cosine", "history.json"),
    ("cache", "*.json"),
    ("cache", "eval_reproduce.npz"),
    ("cache/figs", "*.png"),
]

# Hard-exclude even if a glob catches them.
EXCLUDE_NAMES = {"latest.pt", "emergency.pt", "__pycache__"}


def collect() -> list[Path]:
    files = []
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
    ap.add_argument("--tag", default="raddino_lora")
    args = ap.parse_args()

    stamp = date.today().isoformat()
    out = REPO / f"archive_{args.tag}_{stamp}.zip"

    files = collect()
    if not files:
        sys.exit("ERROR: nothing to archive (check INCLUDE paths).")

    total = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            arc = p.relative_to(REPO)
            z.write(p, arc)
            total += p.stat().st_size

    logger.info(f"Archive: {out}")
    logger.info(f"  files: {len(files)}")
    logger.info(f"  uncompressed: {total/1e6:.1f} MB")
    logger.info(f"  compressed:   {out.stat().st_size/1e6:.1f} MB")
    logger.info(f"\nAdd to .gitignore if not already: {out.name}")


if __name__ == "__main__":
    main()
