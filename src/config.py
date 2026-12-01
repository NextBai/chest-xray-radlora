"""NIH ChestX-ray14 — centralized config.

RTX 5090 Blackwell sm_120 guardrails (non-negotiable):
  - bf16 (Blackwell-native, no GradScaler)
  - SDPA attention (FA4 NOT supported on sm_120; FA2 unneeded)
  - channels_last memory layout
  - single-card, NO DDP (segfaults on sm_120)
  - torch.set_float32_matmul_precision("high")  (matmul TF32)
  - torch.backends.cudnn.benchmark=True (fixed 518² shapes → cuDNN autotune
    conv algos; TF32 conv already on via cudnn.allow_tf32 default. Applied
    inline in 07/15/infer — one-shot scripts with small --limit skip it
    because autotune overhead dominates short runs.)
  - NEVER xformers (force-downgrades torch)
"""
import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "NIH-chest-xray"
ENTRY_CSV = DATA_ROOT / "Data_Entry_2017.csv"
BBOX_CSV = DATA_ROOT / "BBox_List_2017.csv"
TRAIN_VAL_LIST = DATA_ROOT / "train_val_list.txt"
TEST_LIST = DATA_ROOT / "test_list.txt"

CACHE_DIR = REPO_ROOT / "cache"
# Organized cache subdirs (2026-07-01 restructure). Scripts reference these
# constants, never hardcode CACHE_DIR / "xxx.json" — keeps paths in one place.
CKPT_DIR = CACHE_DIR / "ckpt"             # best.pt + history.json per training tag
RESULTS_DIR = CACHE_DIR / "results"       # result JSONs + eval_reproduce.npz + soft_targets_train.npy
FIGS_DIR = CACHE_DIR / "figs"             # publication figures
INDEX_DIR = CACHE_DIR / "index"           # rebuildable indexes (image_index.pkl)
# Rebuildable large intermediates (deleted after research close; scripts recreate on demand).
FEATURES_DIR = CACHE_DIR / "features"     # Rad-DINO frozen embeddings (24G, 02/05 rebuild)
MASKS_DIR = CACHE_DIR / "masks"
SCRATCH_DIR = CACHE_DIR / "scratch_imgs"  # from-scratch CLAHE uint8 PNG (08 rebuild)
LORA_CACHE_DIR = CACHE_DIR / "lora_imgs"  # 518x518 uint8 LoRA cache (11 rebuild)
IMAGE_INDEX = INDEX_DIR / "image_index.pkl"

# ── Label space (14 pathology classes, canonical order) ──────────────────
CLASSES_14 = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]
NUM_CLASSES = len(CLASSES_14)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_14)}

# ── Rad-DINO (frozen feature extractor) ──────────────────────────────────
RAD_DINO_ID = "microsoft/rad-dino"
EMBED_DIM = 768
# BitImageProcessor preset: shortest_edge=518, mean/std CXR-specific
RAD_DINO_INPUT = 518
RAD_DINO_MEAN = (0.5307, 0.5307, 0.5307)
RAD_DINO_STD = (0.2583, 0.2583, 0.2583)

# ── DINOv3 (frozen feature extractor, 階段 A — 2026-06-30) ────────────────
# Meta AI 2025-08 SSL foundation model (Gram Anchoring, LVD-1689M web images).
# 與 Rad-DINO 並存, 區分命名不覆蓋前身. 階段 A = ViT-L/16 frozen + attn-pool.
# gated model: 須模型授權方本人於 HF 接受 Meta 條款後才能下載權重.
DINOv3_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINOv3_EMBED_DIM = 1024            # ViT-L hidden_size (Rad-DINO=768)
DINOv3_PATCH = 16                  # patch size (Rad-DINO=14)
DINOv3_INPUT = 512                 # 16 的倍數; 512² → 32×32 = 1024 patch tokens
DINOv3_REGISTER = 4                # num_register_tokens (forward 時從 config 動態讀)
DINOv3_MEAN = (0.485, 0.456, 0.406)   # ImageNet stats (DINOv3=web-image SSL, 非 CXR)
DINOv3_STD = (0.229, 0.224, 0.225)
DINOV3_CACHE_DIR = CACHE_DIR / "dinov3_imgs"   # 512² uint8 中間產物

# ── Hardware guardrails (RTX 5090 Blackwell sm_120) ──────────────────────
BF16 = True
CHANNELS_LAST = True
USE_SDPA = True        # F.scaled_dot_product_attention; no FA4 on sm_120
NO_DDP = True          # single-card; DDP segfaults on sm_120
COMPILE_MODE = "default"
# compile mode: "default" = kernel fusion only, NO CUDA Graphs. Both
# "max-autotune" and "reduce-overhead" enable CUDA Graphs which collide with
# the attention head's LayerNorm on backward ("accessing tensor output of
# CUDAGraphs that has been overwritten") — mark_step_begin did not resolve it
# because the cudagraph wraps the compiled backward too. "default" sidesteps
# CUDA Graphs entirely while still fusing kernels (the skill-recommended safe
# mode). Effective batch = TRAIN_BATCH * GRAD_ACCUM. bs=16 is the validated
# sweet spot (bs>=48 thrashes the allocator); grad_accum scales effective
# batch without VRAM cost for LR-tuning experiments. Default 1 = no accumulation.
GRAD_ACCUM = 1

# ── Feature extraction & DataLoader ──────────────────────────────────────
# Benchmarked on RTX 5090 + 24-core CPU: 78 img/s, peak 2.7GB.
# Bottleneck is CPU preprocessing (not GPU), so workers matter more than batch.
# CPU: Intel Core Ultra 9 285 (24C/24T). NUM_WORKERS=16 ate 67% of cores and
# caused CPU contention — the root cause of the --limit runaway that starved
# the LoRA experiment. Cap at 8 and leave headroom for concurrent CPU work
# (preprocess, NPU compile, etc.). Override per-script with --workers.
EXTRACT_BATCH = 64
NUM_WORKERS = min(8, max(2, (os.cpu_count() or 8) - 4))   # 8 on 24-core
TRAIN_BATCH = 16
PIN_MEMORY = True
# Explicit prefetch (DataLoader default is 2) hides CPU-prep latency on the
# CPU-bound extraction/training loaders. Only applies when num_workers > 0.
PREFETCH_FACTOR = 4

# ── Preprocessing toggles ────────────────────────────────────────────────
# Frozen Rad-DINO uses its preset transform (518 + CXR norm).
# CLAHE / lung-mask / per-image-zscore are OFF for the frozen path
# (domain shift on a frozen encoder hurts embedding quality).
# They remain available for future from-scratch training.
USE_LUNG_MASK = False
USE_CLAHE = False
PER_IMAGE_ZSCORE = False

# ── Training (linear probe; for later train.py) ──────────────────────────
LR = 1e-3
EPOCHS = 20
FOCAL_GAMMA = 2.0
PATIENT_VAL_SIZE = 0.10
SEED = 42


def dump() -> dict:
    """Return all config constants as a dict (for serialization / debugging)."""
    import inspect
    frame = inspect.currentframe()
    return {
        name: val for name, val in frame.f_back.f_locals.items()
        if name.isupper() and not name.startswith("_") and not callable(val)
    }
