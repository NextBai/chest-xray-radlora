"""Single-image inference — predict 14 pathology classes from one chest X-ray.

Root-level entry point. Loads the SOTA LoRA checkpoint (r16_all_aug_g37, TEST 0.8462),
runs one image through Rad-DINO LoRA + AttentionPoolProbe, and prints per-class
probabilities + Youden-optimal binary predictions.

Usage:
  python infer.py                                    # uses IMAGE_PATH at top of file
  python infer.py --image path/to/cxr.png            # specify image
  python infer.py --check-deps                       # verify model loads only
  python infer.py --help                             # show all options

Reuses the frozen-preprocessing pipeline (prepare_for_rad_dino) and the exact
model-build / checkpoint-load logic from scripts/eval/eval_reproduce.py — bit-exact
same inference path, just without the DataLoader wrapping.

sm_120 guardrails: bf16 autocast, inference_mode, single-card, no DDP.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

# ── 固定路徑（編輯這裡即可,不需命令行參數）────────────────────────────
IMAGE_PATH = "samples/00000013_005.png"
CKPT_TAG = "r16_all_aug_g37"   # SOTA 0.8462 (attnpool g37); 改成其他 tag 用其他 checkpoint
# ──────────────────────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

from config import (CKPT_DIR, RESULTS_DIR, EMBED_DIM, NUM_CLASSES, CLASSES_14, SEED)
from data.preprocess import prepare_for_rad_dino
from models.backbone import RadDinoLoRA
from models.head import AttentionPoolProbe

DEVICE = "cuda"
GRID = 37   # full Rad-DINO patch res (A/B: 0.8462 vs 0.8458 @ g12, zero cost)
# Per-class Youden-optimal thresholds (maximizes TPR-FPR on NIH test), loaded
# from the reproduce report so binary predictions match the published metrics.
THRESHOLDS_PATH = RESULTS_DIR / "eval_reproduce.json"


def build_model(tag: str):
    """Load LoRA backbone + attn-pool head from best.pt (mirrors 15)."""
    ckpt = CKPT_DIR / tag / "best.pt"
    if not ckpt.exists():
        sys.exit(f"ERROR: checkpoint not found: {ckpt}\n"
                 f"  available tags: {sorted(p.name for p in CKPT_DIR.iterdir())}")
    backbone = RadDinoLoRA(grid=GRID, lora_r=16, lora_alpha=16,
                           target_modules="all", grad_ckpt=False).to(DEVICE)
    head = AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                              hidden=512, dropout=0.4).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    backbone.net.load_state_dict(ck["lora_sd"], strict=False)
    head.load_state_dict(ck["head_sd"])
    backbone.eval(); head.eval()
    return backbone, head


def load_thresholds() -> dict[str, float]:
    """Per-class Youden thresholds from the reproduce report."""
    if not THRESHOLDS_PATH.exists():
        sys.exit(f"ERROR: thresholds report not found: {THRESHOLDS_PATH}\n"
                 f"  run scripts/eval/eval_reproduce.py --tag {CKPT_TAG} first.")
    r = json.load(open(THRESHOLDS_PATH, encoding="utf-8"))
    return {c: r["per_class"][c]["threshold"] for c in CLASSES_14}


@torch.inference_mode()
def predict(backbone, head, img_path: str) -> np.ndarray:
    """Run one image → 14-d sigmoid probabilities."""
    x = prepare_for_rad_dino(img_path)  # CHW float32 3×518×518
    x = torch.from_numpy(x).unsqueeze(0).to(DEVICE)  # 1×3×518×518
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        feats = backbone(x)            # 1×144×768
        logits = head(feats.float())   # 1×14
    return torch.sigmoid(logits).float().cpu().numpy()[0]


def _check_deps() -> None:
    """Verify model loads successfully without running inference."""
    logger.info("Checking dependencies...")
    try:
        import transformers, peft, timm, sklearn, cv2
        logger.info(f"  transformers {transformers.__version__}  OK")
        logger.info(f"  peft {peft.__version__}  OK")
        logger.info(f"  timm {timm.__version__}  OK")
        logger.info(f"  sklearn {sklearn.__version__}  OK")
        logger.info(f"  cv2 {cv2.__version__}  OK")
    except ImportError as e:
        sys.exit(f"MISSING: {e}")

    if not torch.cuda.is_available():
        logger.warning("  WARNING: CUDA not available (CPU-only mode)")
    else:
        logger.info(f"  torch {torch.__version__}  CUDA {torch.version.cuda}  GPU: {torch.cuda.get_device_name(0)}  OK")

    logger.info("Loading model...")
    backbone, head = build_model(CKPT_TAG)
    logger.info(f"  backbone loaded ({sum(p.numel() for p in backbone.parameters()):,} params)")
    logger.info(f"  head loaded ({sum(p.numel() for p in head.parameters()):,} params)")
    logger.info(f"  {len(CLASSES_14)} classes: {', '.join(CLASSES_14)}")
    logger.info("All checks passed.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="NIH ChestX-ray14 inference (14-class multi-label CXR)")
    ap.add_argument("--image", type=str, default=IMAGE_PATH,
                    help="path to chest X-ray image")
    ap.add_argument("--tag", type=str, default=CKPT_TAG,
                    help="checkpoint tag (default: r16_all_aug_g37)")
    ap.add_argument("--check-deps", action="store_true",
                    help="verify model loads without running inference")
    args = ap.parse_args()

    if args.check_deps:
        _check_deps()
        return

    img_path = args.image
    if not Path(img_path).exists():
        sys.exit(f"ERROR: image not found: {img_path}\n"
                 f"  use --image <path> or edit IMAGE_PATH at the top of infer.py.")

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True  # fixed 518² → autotune patch_embed conv

    backbone, head = build_model(args.tag)
    thresholds = load_thresholds()
    probs = predict(backbone, head, img_path)

    # Per-class: probability + Youden-optimal binary prediction, sorted by prob.
    rows = [{"class": name, "prob": float(probs[c]),
             "pred": int(probs[c] >= thresholds[name])}
            for c, name in enumerate(CLASSES_14)]
    rows.sort(key=lambda r: r["prob"], reverse=True)
    positive = [r for r in rows if r["pred"]]

    logger.info(f"\n{'='*56}")
    logger.info(f"  NIH ChestX-ray14 inference  |  tag={args.tag}  (TEST AUROC 0.8462)")
    logger.info(f"  image: {img_path}")
    logger.info(f"{'='*56}")
    logger.info(f"  {'class':22s} {'prob':>7s}  {'pred':>4s}  {'thr':>6s}")
    logger.info(f"  {'-'*22} {'-'*7}  {'-'*4}  {'-'*6}")
    for r in rows:
        flag = "  <-- POS" if r["pred"] else ""
        logger.info(f"  {r['class']:22s} {r['prob']:7.4f}  {r['pred']:4d}  "
              f"{thresholds[r['class']]:6.3f}{flag}")
    logger.info(f"{'-'*56}")
    pos_names = ", ".join(r["class"] for r in positive) or "(none)"
    logger.info(f"  POSITIVE findings ({len(positive)}): {pos_names}")
    logger.info(f"{'='*56}\n")


if __name__ == "__main__":
    main()
