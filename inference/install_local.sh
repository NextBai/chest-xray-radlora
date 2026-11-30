#!/usr/bin/env bash
# Install nih_cxr_model from canonical source (editable mode)
# Points to CXR/NIH/ as the single source of truth
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Installing nih_cxr_model from canonical CXR/NIH..."
pip install -e "$SCRIPT_DIR/../../CXR/NIH"
echo "Done. nih_cxr_model is now importable."
