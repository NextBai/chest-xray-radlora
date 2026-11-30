#!/usr/bin/env bash
# NIH ChestX-ray14 — dependency install (cross-platform)
# Detects OS and selects correct torch index URL for CUDA 12.8.
set -euo pipefail

echo "Installing NIH ChestX-ray14 dependencies..."

pip install --upgrade pip

# Detect platform for torch index URL
OS="$(uname -s)"
case "$OS" in
    Linux)
        # Linux: CUDA 12.8 wheels available
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        ;;
    Darwin)
        # macOS: CPU-only or MPS (no cu128)
        echo "macOS detected: installing CPU/MPS torch (no CUDA)..."
        pip install torch torchvision
        ;;
    MINGW*|MSYS*|CYGWIN*)
        # Windows Git Bash: cu128 wheels
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
        ;;
    *)
        echo "Unknown OS '$OS', installing default torch..."
        pip install torch torchvision
        ;;
esac

pip install transformers timm peft safetensors einops huggingface_hub
pip install pandas opencv-python scikit-learn numpy Pillow
pip install pyyaml tqdm matplotlib

echo "Verifying imports..."
python -c "
import torch, torchvision, transformers, timm, pandas, cv2, sklearn, numpy
print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
print('all imports OK')
"

echo "Done."
