"""Ollama 健康檢查 — 背景 thread 週期性 ping,狀態變化時 emit。

與 CircuitBreaker 完全解耦:
  - CB 在 ollama_resilience.py 管實際 request 的失敗/恢復
  - 本檔只負責可達性監控(GET /api/tags,只查模型列表,無 LLM 呼叫)
  - 兩者事件可觸發 UI 狀態同步,但不互相耦合

事件: ollama_status
  payload: {state, latency_ms?, models_count?, message?}
  state: "healthy" | "unreachable" | "degraded"  (degraded 留給未來擴充)
"""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

from config_webapp import (
    OLLAMA_HEALTH_INTERVAL_SEC,
    OLLAMA_HEALTH_TIMEOUT_SEC,
    OLLAMA_URL,
)

logger = logging.getLogger(__name__)

_LAST_STATE: dict[str, Any] = {"state": None, "ts": 0.0}


def _check_once() -> tuple[str, dict[str, Any]]:
    """單次 ping,回傳 (state, detail)。"""
    start = time.perf_counter()
    try:
        resp = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=OLLAMA_HEALTH_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - start) * 1000.0
        models = resp.json().get("models", [])
        return "healthy", {
            "latency_ms": round(latency_ms, 1),
            "models_count": len(models),
        }
    except (requests.ConnectionError, requests.Timeout) as e:
        return "unreachable", {"message": type(e).__name__}
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        return "unreachable", {"message": f"HTTP {status}"}
    except Exception as e:  # noqa: BLE001
        return "unreachable", {"message": f"{type(e).__name__}: {e}"}


def _loop(socketio) -> None:
    """背景 thread:週期性 ping,只在狀態變化時 emit。"""
    logger.info("Ollama health loop started (interval=%ss)",
                OLLAMA_HEALTH_INTERVAL_SEC)
    while True:
        state, detail = _check_once()
        now = time.monotonic()
        # 只在狀態變化時 emit(避免 log 噪音 + 廣播風暴)
        if state != _LAST_STATE["state"]:
            payload = {"state": state, **detail}
            try:
                socketio.emit("ollama_status", payload, namespace="/")
            except Exception as e:  # noqa: BLE001
                logger.debug("emit ollama_status failed: %s", e)
            _LAST_STATE["state"] = state
            _LAST_STATE["ts"] = now
            logger.info("Ollama status -> %s %s", state, detail)
        time.sleep(OLLAMA_HEALTH_INTERVAL_SEC)


def start(socketio) -> None:
    """啟動 health loop(背景 task)。App 啟動時呼叫一次即可。"""
    socketio.start_background_task(_loop, socketio)
    logger.debug("Ollama health loop scheduled")


def get_last_state() -> dict[str, Any]:
    """測試 / 監控用:取得最近一次 emit 的狀態。"""
    return dict(_LAST_STATE)


def reset_for_testing() -> None:
    """測試輔助:重置 module-level 狀態。"""
    _LAST_STATE["state"] = None
    _LAST_STATE["ts"] = 0.0
