#!/usr/bin/env bash
# 展示側依賴安裝 / install demo dependencies
#
# 本倉採「單倉」佈局：推論核心就是倉庫根的 infer.py + src/，
# inference_bridge.py 會把它們加進 sys.path，因此**不需要**把訓練側做成
# editable install（舊版此腳本指向研究工作目錄的 ../../CXR/NIH，在公開版佈局下
# 不存在、且倉庫根無 packaging 檔，會直接失敗）。
#
# 用法 / usage:  cd inference && bash install_local.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"

echo "[1/2] pip install -r requirements_webapp.txt"
"$PY" -m pip install -r "$SCRIPT_DIR/requirements_webapp.txt"

echo "[2/2] 檢查推論核心是否可解析 / resolve inference core"
"$PY" -c "
import sys, pathlib, importlib.util
sys.path.insert(0, str(pathlib.Path('$SCRIPT_DIR') / 'webapp'))
from config_webapp import REPO
print('  repo root resolved ->', REPO)
print('  infer.py present   ->', (REPO / 'infer.py').is_file())
print('  torch importable   ->', importlib.util.find_spec('torch') is not None)
"

echo "Done. 啟動 / run: python webapp/app.py（需 CUDA GPU + 本地 Ollama；測試免 GPU）"
