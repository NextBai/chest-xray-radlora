"""CircuitBreaker 純邏輯單元測試 — 無 IO、無 Flask 依賴。"""
from __future__ import annotations

import time

import pytest
import requests

from ollama_resilience import CircuitBreaker, CircuitState


@pytest.fixture
def cb():
    """短 recovery 方便測試,threshold=3。"""
    return CircuitBreaker(
        failure_threshold=3,
        recovery_sec=0.1,         # 100ms
        half_open_probes=1,
    )


def test_initial_state_is_closed(cb):
    assert cb.state() == CircuitState.CLOSED


def test_allow_request_when_closed(cb):
    assert cb.allow_request() is True


def test_record_success_resets_failure_count(cb):
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    # 成功後計數 reset,新一輪失敗要 3 次才會 OPEN
    cb.record_failure()
    cb.record_failure()
    assert cb.state() == CircuitState.CLOSED


def test_three_consecutive_failures_opens_circuit(cb):
    cb.record_failure()
    cb.record_failure()
    cb.record_failure()
    assert cb.state() == CircuitState.OPEN


def test_open_circuit_rejects_requests(cb):
    for _ in range(3):
        cb.record_failure()
    assert cb.allow_request() is False


def test_open_circuit_transitions_to_half_open_after_recovery(cb):
    for _ in range(3):
        cb.record_failure()
    assert cb.state() == CircuitState.OPEN
    time.sleep(0.15)  # 超過 recovery_sec=0.1
    assert cb.state() == CircuitState.HALF_OPEN


def test_half_open_allows_probe_request(cb):
    for _ in range(3):
        cb.record_failure()
    time.sleep(0.15)
    assert cb.allow_request() is True


def test_half_open_success_closes_circuit(cb):
    for _ in range(3):
        cb.record_failure()
    time.sleep(0.15)
    assert cb.state() == CircuitState.HALF_OPEN
    cb.record_success()
    assert cb.state() == CircuitState.CLOSED


def test_half_open_failure_reopens_circuit_with_new_timer(cb):
    for _ in range(3):
        cb.record_failure()
    time.sleep(0.15)
    assert cb.state() == CircuitState.HALF_OPEN
    cb.record_failure()  # 探測失敗
    assert cb.state() == CircuitState.OPEN
    # 新一輪計時開始(秒數小於原 recovery)
    assert cb.seconds_until_probe() <= 0.1


# ── call_with_breaker 整合測試 ──────────────────────────────────
import requests
from unittest.mock import patch

from ollama_resilience import CircuitOpenError, call_with_breaker


def _reset_breaker():
    """每個 test 開始前重置 CB 狀態(避免測試間污染)。"""
    from ollama_resilience import get_breaker
    cb = get_breaker()
    cb._state = CircuitState.CLOSED
    cb._failure_count = 0
    cb._opened_at = 0.0
    cb._probes_in_flight = 0


def test_call_returns_result_on_success():
    _reset_breaker()
    assert call_with_breaker(lambda: "ok") == "ok"


def test_call_retries_on_connection_error():
    _reset_breaker()
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("down")
        return "ok"

    with patch("ollama_resilience.time.sleep"):  # 加速測試
        assert call_with_breaker(flaky, max_attempts=3, backoff_base=0.01) == "ok"
    assert calls["n"] == 3


def test_call_raises_after_max_attempts():
    _reset_breaker()

    def always_fail():
        raise requests.ConnectionError("down")

    with patch("ollama_resilience.time.sleep"):
        with pytest.raises(requests.ConnectionError):
            call_with_breaker(always_fail, max_attempts=3, backoff_base=0.01)


def test_call_does_not_retry_4xx():
    _reset_breaker()
    calls = {"n": 0}

    def bad_request():
        calls["n"] += 1
        resp = requests.Response()
        resp.status_code = 400
        raise requests.HTTPError(response=resp)

    with patch("ollama_resilience.time.sleep"):
        with pytest.raises(requests.HTTPError):
            call_with_breaker(bad_request, max_attempts=3, backoff_base=0.01)
    assert calls["n"] == 1  # 不 retry


def test_call_retries_5xx():
    _reset_breaker()
    calls = {"n": 0}

    def server_error():
        calls["n"] += 1
        if calls["n"] < 2:
            resp = requests.Response()
            resp.status_code = 500
            raise requests.HTTPError(response=resp)
        return "ok"

    with patch("ollama_resilience.time.sleep"):
        assert call_with_breaker(server_error, max_attempts=3, backoff_base=0.01) == "ok"
    assert calls["n"] == 2


def test_call_open_circuit_raises_immediately():
    _reset_breaker()
    from ollama_resilience import get_breaker
    cb = get_breaker()
    # 強制 CB 進入 OPEN
    for _ in range(3):
        cb.record_failure()
    assert cb.state() == CircuitState.OPEN

    calls = {"n": 0}

    def should_not_run():
        calls["n"] += 1
        return "ok"

    with pytest.raises(CircuitOpenError):
        call_with_breaker(should_not_run)
    assert calls["n"] == 0


def test_repeated_failures_open_circuit():
    _reset_breaker()

    def fail():
        raise requests.ConnectionError("down")

    with patch("ollama_resilience.time.sleep"):
        # 每次 call:3 次 retry 全失敗 → record_failure(計數 +1)
        # call 1: count 0→1,仍 CLOSED,raise ConnectionError
        with pytest.raises(requests.ConnectionError):
            call_with_breaker(fail, max_attempts=3, backoff_base=0.01)
        # call 2: count 1→2,仍 CLOSED,raise ConnectionError
        with pytest.raises(requests.ConnectionError):
            call_with_breaker(fail, max_attempts=3, backoff_base=0.01)
        # call 3: count 2→3,record_failure 觸發 OPEN,但這次 call 仍 raise ConnectionError
        with pytest.raises(requests.ConnectionError):
            call_with_breaker(fail, max_attempts=3, backoff_base=0.01)
        # call 4: CB 已是 OPEN,allow_request 直接 False → fail-fast CircuitOpenError
        with pytest.raises(CircuitOpenError):
            call_with_breaker(fail, max_attempts=3, backoff_base=0.01)
        # 確認 CB 狀態
        from ollama_resilience import get_breaker
        assert get_breaker().state() == CircuitState.OPEN


# ── ollama_status._check_once 單元測試(不真連 Ollama)────────────
from unittest.mock import MagicMock

import ollama_status


def test_check_once_healthy():
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json.return_value = {"models": [{"name": "x"}, {"name": "y"}]}
    with patch("ollama_status.requests.get", return_value=fake_resp):
        state, detail = ollama_status._check_once()
    assert state == "healthy"
    assert detail["models_count"] == 2
    assert "latency_ms" in detail


def test_check_once_connection_error():
    with patch("ollama_status.requests.get",
               side_effect=requests.ConnectionError("refused")):
        state, detail = ollama_status._check_once()
    assert state == "unreachable"
    assert "ConnectionError" in detail["message"]


def test_check_once_timeout():
    with patch("ollama_status.requests.get",
               side_effect=requests.Timeout("slow")):
        state, detail = ollama_status._check_once()
    assert state == "unreachable"
    assert "Timeout" in detail["message"]


def test_get_last_state_initially_none():
    ollama_status.reset_for_testing()
    s = ollama_status.get_last_state()
    assert s["state"] is None
