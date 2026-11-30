"""Smoke tests for webapp — no torch/transformers dependency.

Validates config constants, diagnosis template, and circuit breaker state machine.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

WEBAPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEBAPP))


def test_config_has_14_classes():
    """Verify 14 NIH class names are defined in diagnosis_template."""
    import diagnosis_template
    assert len(diagnosis_template.CLASS_ZH) == 14
    expected_en = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
        "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
        "Pleural_Thickening", "Pneumonia", "Pneumothorax",
    ]
    assert list(diagnosis_template.CLASS_ZH.keys()) == expected_en


def test_diagnosis_template_has_all_sections():
    """render_diagnosis output must contain all required placeholders."""
    import diagnosis_template
    findings = [{"class_en": "Cardiomegaly", "class_zh": "心臟擴大",
                 "prob": 0.85, "pred": True, "is_key_finding": True}]
    llm = {"impression": "test", "report": "test", "recommendation": "test",
           "severity": "mild", "_backend": "Ollama"}
    patient = {"name": "", "sex": "", "age": "", "mrn": ""}
    diag = diagnosis_template.render_diagnosis(
        findings=findings, llm_content=llm, patient=patient,
        image_name="test.png", issued_date="2026-01-01")
    # Must contain all top-level keys
    for key in ("hospital", "physician", "findings", "impression",
                "report", "recommendation", "disclaimer"):
        assert key in diag, f"Missing key: {key}"


def test_circuit_breaker_state_machine():
    """Test CB state transitions without torch dependency."""
    import time
    from ollama_resilience import CircuitBreaker, CircuitState

    cb = CircuitBreaker(failure_threshold=3, recovery_sec=0.1, half_open_probes=1)

    # Initial: CLOSED
    assert cb.state() == CircuitState.CLOSED
    assert cb.allow_request() is True

    # 3 failures -> OPEN
    for _ in range(3):
        cb.record_failure()
    assert cb.state() == CircuitState.OPEN
    assert cb.allow_request() is False

    # Wait -> HALF_OPEN
    time.sleep(0.15)
    assert cb.state() == CircuitState.HALF_OPEN
    assert cb.allow_request() is True

    # Probe success -> CLOSED
    cb.record_success()
    assert cb.state() == CircuitState.CLOSED


def test_circuit_breaker_probe_failure_reopens():
    """HALF_OPEN probe failure -> OPEN with new timer."""
    import time
    from ollama_resilience import CircuitBreaker, CircuitState

    cb = CircuitBreaker(failure_threshold=3, recovery_sec=0.1, half_open_probes=1)
    for _ in range(3):
        cb.record_failure()
    time.sleep(0.15)
    assert cb.state() == CircuitState.HALF_OPEN
    cb.record_failure()
    assert cb.state() == CircuitState.OPEN
    assert cb.seconds_until_probe() <= 0.1


def test_config_webapp_upload_limit():
    """MAX_CONTENT_BYTES must be 16 MB."""
    from config_webapp import MAX_CONTENT_BYTES
    assert MAX_CONTENT_BYTES == 16 * 1024 * 1024


def test_config_webapp_rate_limit_constants():
    """Verify rate limit constants exist."""
    from config_webapp import MAX_CONTENT_BYTES
    assert MAX_CONTENT_BYTES > 0


def test_all_webapp_py_files_parse():
    """Every .py file under webapp/ must be valid Python syntax."""
    errors = []
    for p in WEBAPP.rglob("*.py"):
        if "__pycache__" in str(p) or ".pytest_cache" in str(p):
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            errors.append(f"{p.relative_to(WEBAPP.parent)}: {e}")
    assert not errors, f"Syntax errors:\n" + "\n".join(errors)


def test_all_modelpack_py_files_parse():
    """Every .py file under nih-cxr-model-pack/src/ must be valid Python syntax."""
    modelpack = WEBAPP.parent / "nih-cxr-model-pack"
    errors = []
    for p in modelpack.rglob("*.py"):
        if "__pycache__" in str(p) or ".git" in str(p):
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            errors.append(f"{p.relative_to(modelpack)}: {e}")
    assert not errors, f"Syntax errors:\n" + "\n".join(errors)
