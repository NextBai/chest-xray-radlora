"""推論橋接 — 模型單例 lazy-load,封裝 infer.py 供 WebAPP 呼叫。

模型載入昂貴(Rad-DINO 86M + LoRA + head),Flask 啟動後常駐記憶體,
避免每次請求重載。執行緒安全靠 GIL + inference_mode(推論無突變)。

reuse infer.py 的 build_model/predict/load_thresholds,不重複推論邏輯
(單一真源,避免漂移)。

HF offline cache: models loaded via _load_pretrained() in backbone.py,
which tries local cache (CXR_RAD_DINO_LOCAL env or cache/models/rad-dino/)
before falling back to HF download.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from config_webapp import CKPT_TAG, DEVICE, REPO, SRC, WARMUP_DUMMY_SHAPE

# 將 repo root + src 加入 path,使 infer.py 及其內部 import 可用
for p in (str(REPO), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import infer  # noqa: E402  (path 調整後才能 import)


class _ModelHolder:
    """模組級單例,首次呼叫載入,之後直接回傳。"""

    def __init__(self) -> None:
        self._backbone = None
        self._head = None
        self._thresholds = None
        self._lock = threading.Lock()
        self._loaded = False
        self._warmed = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:   # double-check
                return
            # infer.main 會重設 seed/cudnn,這裡只取模型不跑 main
            import torch  # noqa: E402
            torch.manual_seed(infer.SEED)
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
            self._backbone, self._head = infer.build_model(CKPT_TAG)
            self._thresholds = infer.load_thresholds()
            self._loaded = True

    def warmup(self) -> None:
        """背景暖啟:假影像 1 次 predict,觸發 cuDNN autotune + LoRA 編譯。

        須先 ensure_loaded()(若模型未載,會自動走 lazy-load)。

        WARMUP_RUN_PREDICT 環境變數控制是否跑假影像 predict:
          - "0" / 未設 → 跳過 predict(僅 ensure_loaded + 設 _warmed)
            適合 demo / 開發環境避免無謂 GPU 開銷,或 CUDA 不可用時
          - "1"         → 跑 1 次 dummy predict(觸發 cuDNN autotune +
            PEFT LoRA JIT 編譯,首次真實推論零冷啟)

        失敗不 raise(背景 thread,失敗訊息由呼叫端 log)。
        """
        self.ensure_loaded()
        run_predict = os.environ.get("WARMUP_RUN_PREDICT", "0") == "1"
        if not run_predict:
            self._warmed = True
            return
        try:
            import torch  # noqa: E402
            if not torch.cuda.is_available():
                self._warmed = True
                return
            dummy = torch.zeros(*WARMUP_DUMMY_SHAPE, device=DEVICE)
            with torch.inference_mode():
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    _ = self._head(self._backbone(dummy).float())
            self._warmed = True
        except Exception:  # noqa: BLE001
            # 暖啟失敗不擋 App,標記未 warmed,首請求走 lazy-load 既有路徑
            self._warmed = False

    @property
    def backbone(self):
        return self._backbone

    @property
    def head(self):
        return self._head

    @property
    def thresholds(self):
        return self._thresholds


_HOLDER = _ModelHolder()


def model_status() -> dict[str, Any]:
    """回報模型載入狀態(供前端進度顯示)。"""
    return {
        "loaded": _HOLDER._loaded,
        "warmed": _HOLDER._loaded and _HOLDER._warmed,
        "ckpt_tag": CKPT_TAG,
        "device": DEVICE,
    }


def run_inference(img_path: str) -> dict[str, Any]:
    """單張影像推論 → 14 類機率 + Youden 二值預測。

    回傳 {probs: {class: float}, preds: {class: bool}, thresholds: {...}}
    """
    if not Path(img_path).exists():
        raise FileNotFoundError(f"影像不存在: {img_path}")

    _HOLDER.ensure_loaded()
    probs_arr = infer.predict(_HOLDER.backbone, _HOLDER.head, img_path)
    thresholds = _HOLDER.thresholds

    probs = {}
    preds = {}
    for c, name in enumerate(infer.CLASSES_14):
        p = float(probs_arr[c])
        probs[name] = p
        preds[name] = bool(p >= thresholds[name])

    return {
        "probs": probs,
        "preds": preds,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "ckpt_tag": CKPT_TAG,
    }
