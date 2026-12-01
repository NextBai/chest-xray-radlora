"""WebAPP 硬編碼設定 — 學術研究驗證用。

設計決策:硬編碼即可,禁止命令行參數。Ollama 連線(URL/MODEL)採環境變數優先
+ 硬編碼預設,方便替換模型不動碼。純本地推論與生成,無雲端 API key。

所有路徑與超參數在此單點定義,其餘模組一律從此匯入,不 hardcode。
"""
from __future__ import annotations

import os
from pathlib import Path

# ── 路徑 ────────────────────────────────────────────────────────────────
# WebAPP 位於 NIH_WebAPP/webapp/,推論核心位於同層 nih-cxr-model-pack/。
# REPO 指向 model-pack(推論核心 + infer.py + src/ + cache/),不複製推論程式碼
# (單一真源,避免漂移)。
WEBAPP_DIR = Path(__file__).resolve().parent          # NIH_WebAPP/webapp
def _resolve_repo_root() -> Path:
    """推論核心根目錄解析（公開發布佈局友善）。

    優先順序:CXR_MODEL_PACK 環境變數 → 同階 nih-cxr-model-pack → 倉庫根。
    判定基準是該目錄存在 infer.py,避免把推論核心的絕對路徑寫死在程式裡。
    """
    candidates = []
    env = os.environ.get("CXR_MODEL_PACK")
    if env:
        candidates.append(Path(env))
    candidates += [WEBAPP_DIR.parent / "nih-cxr-model-pack", WEBAPP_DIR.parents[1]]
    for cand in candidates:
        if (cand / "infer.py").exists():
            return cand
    return WEBAPP_DIR.parents[1]


REPO = _resolve_repo_root()                        # 推論核心根
SRC = REPO / "src"

# ── 推論模型(沿用 infer.py,不重複定義)────────────────────────────────
CKPT_TAG = "r16_all_aug_g37"   # SOTA 0.8462 (attnpool g37)
DEVICE = "cuda"

# ── LLM 後端(純本地 Ollama)─────────────────────────────────────────────
# 設計決策(2026-07-02):移除雲端 Gemini fallback,純本地 Ollama,無 API key。
# Ollama 0.30.10 + gemma4:26b-a4b-it-qat(vision capability)。
# 原生 API:POST http://localhost:11434/api/chat,images:[b64] + format:schema。
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:26b-a4b-it-qat")
LLM_TEMPERATURE = 0.4   # 醫學報告求穩定,降溫
LLM_TOP_P = 0.9
LLM_TIMEOUT = 180       # 本地 26B 模型生成較慢,給足時限

# ── 推論暖啟(消除冷啟 10-15s)──────────────────────────────────────
# App 啟動即背景暖啟,假影像 1 次 predict 觸發 cuDNN autotune +
# PEFT LoRA adapter JIT 編譯 + channels_last memory layout 預熱。
WARMUP_ON_START = True                  # App 啟動即背景暖啟
WARMUP_DUMMY_SHAPE = (1, 3, 518, 518)   # 與 real predict shape 一致
WARMUP_TIMEOUT_SEC = 30                 # 暖啟失敗 timeout,不擋 App 啟動
WARMUP_DEVICE = "cuda"                  # 沿用既有 DEVICE

# ── Ollama Circuit Breaker + Retry(連線守衛)────────────────────────
# CB 三態:CLOSED → 連續 N 次失敗 → OPEN → T 秒到期 → HALF_OPEN 探測
# → 成功 CLOSED / 失敗 OPEN(重置計時)。Retry 在 CLOSED/HALF_OPEN 內部。
OLLAMA_CB_FAILURE_THRESHOLD = 3         # 連續失敗 N 次開啟
OLLAMA_CB_RECOVERY_SEC = 30             # OPEN 持續時間(秒)
OLLAMA_CB_HALF_OPEN_PROBES = 1          # 半開探測請求數
OLLAMA_RETRY_MAX_ATTEMPTS = 3           # 含首次(總共 3 次嘗試)
OLLAMA_RETRY_BACKOFF_BASE = 1.0         # exponential backoff 起點(秒)

# ── Ollama 健康檢查(背景 thread 週期性 ping)───────────────────────
# 與 CB 解耦:health loop 只負責可達性監控,CB 管實際 request 守衛。
OLLAMA_HEALTH_INTERVAL_SEC = 15         # 背景 ping 週期
OLLAMA_HEALTH_TIMEOUT_SEC = 3           # 單次 ping timeout

# ── 上傳限制 ────────────────────────────────────────────────────────────
MAX_CONTENT_BYTES = 16 * 1024 * 1024   # 16 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
UPLOAD_DIR = Path(__file__).resolve().parent / "_uploads"
# Lazy init: only create dir at runtime, not at import time
_uploaded_dir_initialized = False


def ensure_upload_dir() -> Path:
    """Ensure UPLOAD_DIR exists (lazy, called on first request)."""
    global _uploaded_dir_initialized
    if not _uploaded_dir_initialized:
        UPLOAD_DIR.mkdir(exist_ok=True)
        _uploaded_dir_initialized = True
    return UPLOAD_DIR

# ── 診斷書範本:醫療機構與醫師資訊(學術研究用,空白佔位)─────────────────
# 禁止偽造:不預填任何真實或虛構之醫療機構名稱、醫師姓名、證書字號。
# 前端以佔位底線呈現「待填」狀態。
HOSPITAL = {
    "name": "",
    "address": "",
    "phone": "",
    "license": "",
}
PHYSICIAN = {
    "name": "",
    "license_no": "",
    "title": "",
}

# ── SocketIO 事件名 ─────────────────────────────────────────────────────
EV_PROGRESS = "progress"
EV_INFER_RESULT = "inference_result"
EV_DIAGNOSIS = "diagnosis_complete"
EV_ERROR = "error"
