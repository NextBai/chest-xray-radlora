"""推論橋接測試的環境門檻:需要 torch 與實際權重,否則跳過而非失敗。

倉庫公開發布時刻意不包含權重(.pt/.pth 由 Hugging Face 分发)。本 conftest
讓 torch-free 的核心 CI job 保持綠燈;要跑橋接測試請先下載權重並設定
CXR_MODEL_PACK(或把權重放回預設 cache 位置)。
"""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _has_checkpoint() -> bool:
    roots = [REPO, REPO.parent]
    for root in roots:
        if root.is_dir() and any(list(root.glob("**/*.pt")) + list(root.glob("**/*.pth"))):
            return True
    return False


if importlib.util.find_spec("torch") is None or not _has_checkpoint():
    collect_ignore_glob = ["test_inference_bridge.py"]
