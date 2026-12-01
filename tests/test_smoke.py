"""Smoke tests — no torch/transformers dependency.

Validates config constants and structural invariants that must hold
regardless of GPU availability.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

# Add src/ to path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def test_clASSES_14_count():
    from config import CLASSES_14, NUM_CLASSES
    assert len(CLASSES_14) == 14
    assert NUM_CLASSES == 14


def test_clASSES_14_order():
    """Canonical NIH order must match expected sequence."""
    from config import CLASSES_14
    expected = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
        "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
        "Pleural_Thickening", "Pneumonia", "Pneumothorax",
    ]
    assert CLASSES_14 == expected


def test_cxr_mean_std():
    """Rad-DINO CXR normalization constants."""
    from config import RAD_DINO_MEAN, RAD_DINO_STD
    assert abs(RAD_DINO_MEAN[0] - 0.5307) < 1e-6
    assert abs(RAD_DINO_STD[0] - 0.2583) < 1e-6
    # All channels same (grayscale CXR)
    assert RAD_DINO_MEAN == (0.5307, 0.5307, 0.5307)
    assert RAD_DINO_STD == (0.2583, 0.2583, 0.2583)


def test_backbone_has_offline_fallback():
    """backbone.py must define _load_pretrained or _resolve_cache_dir."""
    bp = REPO / "src" / "models" / "backbone.py"
    src = bp.read_text(encoding="utf-8")
    assert "_load_pretrained" in src or "_resolve_cache_dir" in src, (
        "backbone.py missing offline fallback functions"
    )


def test_config_has_all_magic_numbers():
    """Ensure critical training hyperparams live in config.py."""
    from config import LR, EPOCHS, FOCAL_GAMMA, SEED, TRAIN_BATCH
    assert LR == 1e-3
    assert EPOCHS == 20
    assert FOCAL_GAMMA == 2.0
    assert SEED == 42
    assert TRAIN_BATCH == 16


def test_config_dump_method():
    """config.py should expose a dump() callable."""
    from config import dump
    assert callable(dump)


def test_no_coding_agent_files():
    """發布閘：倉裡不得有任何 Coding Agent 設定檔或代理產物。

    這類檔案描述的是開發者怎麼使用編碼代理，不屬於研究交付物；而且一旦進
    公開倉，清除就得改寫歷史＋force-push，已合併 PR 的 `refs/pull/N/head`
    仍會在服務端留一份可取回的物件。因此用路徑規則在前緣就擋掉，不看內容。
    """
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv",
             ".mypy_cache", ".ruff_cache", "node_modules"}
    agent_dirs = {
        ".claude", ".qoder", ".cursor", ".windsurf", ".aider", ".continue",
        ".augment", ".kiro", ".zed", ".opencode", ".codex", ".superpowers",
    }
    agent_dir_paths = {"docs/superpowers"}
    agent_files = {
        "CLAUDE.md", "AGENTS.md", "GEMINI.md", "QODER.md", "CURSOR.md",
        ".cursorrules", ".windsurfrules", ".clinerules", ".aider.conf.yml",
        ".mcp.json", "copilot-instructions.md",
    }
    hits = []
    for p in REPO.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(REPO).parts
        if skip & set(parts):
            continue
        if agent_dirs & set(parts) or "/".join(parts[:2]) in agent_dir_paths:
            hits.append(p.relative_to(REPO).as_posix())
        elif p.name in agent_files:
            hits.append(p.relative_to(REPO).as_posix())
    assert not hits, (
        "發現 Coding Agent 檔案，本倉發布閘禁止隨倉發布：\n  " + "\n  ".join(sorted(hits))
    )


def test_all_py_files_parse():
    """Every .py file under src/ must be valid Python syntax."""
    src_dir = REPO / "src"
    errors = []
    for p in src_dir.rglob("*.py"):
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            errors.append(f"{p.relative_to(REPO)}: {e}")
    assert not errors, f"Syntax errors:\n" + "\n".join(errors)
