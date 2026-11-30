"""Ollama 連線守衛 — Circuit Breaker + Exponential backoff retry。

三檔分離:
  - ollama_resilience.py (本檔): 純 CB + retry 演算法,無 IO 無 Flask
  - ollama_status.py: 背景 health loop + SocketIO emit
  - llm_service.py: domain 邏輯(prompt / schema / guard),用本檔的 call_with_breaker()

CB 三態:
  CLOSED  -- 連續 N 次失敗 -->  OPEN
  OPEN    -- T 秒到期 -->      HALF_OPEN (允許 1 個探測)
  HALF_OPEN -- 探測成功 -->    CLOSED
  HALF_OPEN -- 探測失敗 -->    OPEN(重置計時)
"""
from __future__ import annotations

import enum
import threading
import time
from typing import Callable, TypeVar

import requests

from config_webapp import (
    OLLAMA_CB_FAILURE_THRESHOLD,
    OLLAMA_CB_HALF_OPEN_PROBES,
    OLLAMA_CB_RECOVERY_SEC,
    OLLAMA_RETRY_BACKOFF_BASE,
    OLLAMA_RETRY_MAX_ATTEMPTS,
)

T = TypeVar("T")


class CircuitState(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# Retry 觸發的失敗類型。4xx 不 retry(明確錯誤)
_RETRYABLE_EXC: tuple[type[Exception], ...] = (
    requests.ConnectionError,
    requests.Timeout,
)


class CircuitBreaker:
    """執行緒安全的三態 CB,時間基準用 time.monotonic。"""

    def __init__(
        self,
        failure_threshold: int = OLLAMA_CB_FAILURE_THRESHOLD,
        recovery_sec: float = OLLAMA_CB_RECOVERY_SEC,
        half_open_probes: int = OLLAMA_CB_HALF_OPEN_PROBES,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_sec = recovery_sec
        self._half_open_probes = half_open_probes

        self._lock = threading.Lock()
        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._opened_at: float = 0.0
        self._probes_in_flight: int = 0

    def state(self) -> CircuitState:
        with self._lock:
            return self._compute_state_locked()

    def allow_request(self) -> bool:
        """回傳 True 若允許發送請求(HALF_OPEN 探測也算允許)。"""
        with self._lock:
            state = self._compute_state_locked()
            if state == CircuitState.CLOSED:
                return True
            if state == CircuitState.HALF_OPEN:
                if self._probes_in_flight < self._half_open_probes:
                    self._probes_in_flight += 1
                    return True
                return False
            return False  # OPEN

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._probes_in_flight = 0
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            self._probes_in_flight = 0
            if self._state == CircuitState.HALF_OPEN:
                # 探測失敗 → 重新 OPEN,重置計時
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
            elif self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()

    def seconds_until_probe(self) -> float:
        """OPEN 狀態下,距離允許探測的剩餘秒數(供監控用)。"""
        with self._lock:
            if self._state != CircuitState.OPEN:
                return 0.0
            elapsed = time.monotonic() - self._opened_at
            return max(0.0, self._recovery_sec - elapsed)

    # ── 內部:讀取時若 OPEN 已到期,順便轉 HALF_OPEN(無 lock 重入風險) ──
    def _compute_state_locked(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            elapsed = time.monotonic() - self._opened_at
            if elapsed >= self._recovery_sec:
                self._state = CircuitState.HALF_OPEN
                self._probes_in_flight = 0
        return self._state


# ── Retry + CB 整合(給 llm_service 用)───────────────────────────
_ollama_cb = CircuitBreaker()


def get_breaker() -> CircuitBreaker:
    """模組級單例 CB(全 app 共用同一個狀態)。"""
    return _ollama_cb


def call_with_breaker(
    fn: Callable[[], T],
    *,
    max_attempts: int = OLLAMA_RETRY_MAX_ATTEMPTS,
    backoff_base: float = OLLAMA_RETRY_BACKOFF_BASE,
) -> T:
    """以 CB + retry 包裝 fn()。

    規則:
      - CB OPEN → 直接 raise CircuitOpenError(快速失敗,不 retry)
      - 失敗類型屬 _RETRYABLE_EXC 或 HTTP 5xx → 進 backoff retry
      - HTTP 4xx → 不 retry,直接 raise
      - max_attempts 含首次(預設 3 = 首次 + 2 retry)
      - backoff: backoff_base * 2^(attempt-1) 秒,預設 1s, 2s
    """
    cb = get_breaker()
    if not cb.allow_request():
        remaining = cb.seconds_until_probe()
        raise CircuitOpenError(
            f"Ollama 連線熔斷中,{remaining:.1f}s 後重試"
        )

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        # 若 CB 已達閾值(由前次 call 累積),直接 fail-fast
        if not cb.allow_request():
            raise CircuitOpenError(
                f"Ollama 連線熔斷中,{cb.seconds_until_probe():.1f}s 後重試"
            )
        try:
            result = fn()
        except requests.HTTPError as e:
            # 4xx 不 retry;5xx retry
            status = getattr(e.response, "status_code", None)
            if status is not None and 400 <= status < 500:
                cb.record_failure()
                raise
            last_exc = e
        except _RETRYABLE_EXC as e:
            last_exc = e
        else:
            cb.record_success()
            return result

        # 失敗處理
        if attempt < max_attempts:
            sleep_sec = backoff_base * (2 ** (attempt - 1))
            time.sleep(sleep_sec)
            # 每次 retry 結束都重新檢查 CB(中間可能已被 health loop 開啟)
            if not cb.allow_request():
                raise CircuitOpenError(
                    f"Ollama 連線熔斷中,{cb.seconds_until_probe():.1f}s 後重試"
                )

    # 全部 attempt 都失敗
    cb.record_failure()
    assert last_exc is not None
    raise last_exc


class CircuitOpenError(RuntimeError):
    """CB 處於 OPEN 狀態,直接拒絕請求(快速失敗)。"""
