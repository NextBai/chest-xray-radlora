"""Pack current src/ into a tar.gz wheel for CXR_Inference sync.

Prints the version (git short hash or timestamp) for traceability.
"""
from __future__ import annotations

import hashlib
import subprocess
import tarfile
import time
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"


def _git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "nogit"


def main() -> None:
    version = _git_hash()
    ts = time.strftime("%Y%m%d_%H%M%S")
    pkg_name = f"nih_cxr_model-{version}-{ts}.tar.gz"
    out_path = REPO / "cache" / pkg_name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sha256 = hashlib.sha256()
    with tarfile.open(out_path, "w:gz") as tar:
        for p in sorted(SRC.rglob("*")):
            if p.is_file() and "__pycache__" not in str(p):
                tar.add(p, arcname=str(p.relative_to(REPO)))
                sha256.update(p.read_bytes())

    digest = sha256.hexdigest()[:16]
    logger.info(f"Package: {out_path}")
    logger.info(f"Version: {version}  |  SHA256[:16]: {digest}")
    logger.info(f"To deploy: copy to CXR_Inference/NIH_WebAPP/nih-cxr-model-pack/")


if __name__ == "__main__":
    main()
