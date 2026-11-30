"""Inference bridge tests — mock Rad-DINO, verify bridge returns 14 floats.

Uses a minimal torch.nn.Module mock instead of real Rad-DINO weights.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

# Add paths
WEBAPP = Path(__file__).resolve().parent.parent
REPO = WEBAPP.parent / "nih-cxr-model-pack"
sys.path.insert(0, str(WEBAPP))
sys.path.insert(0, str(REPO / "src"))


class _MockRadDINO:
    """Minimal mock that returns the right tensor shapes."""

    class config:
        hidden_size = 768

    def __call__(self, pixel_values):
        import torch
        B = pixel_values.shape[0]
        # Return mock output with last_hidden_state [B, 1370, 768] (CLS + 1369 patches)
        return MagicMock(
            last_hidden_state=torch.randn(B, 1370, 768)
        )

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter([])


class _MockLoRA:
    """Mock LoRA backbone that returns [B, 144, 768]."""
    config = MagicMock(hidden_size=768)

    def __call__(self, x):
        import torch
        B = x.shape[0]
        return torch.randn(B, 144, 768)

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter([])

    def state_dict(self):
        return {}


class _MockHead:
    """Mock head that returns [B, 14]."""
    def __call__(self, x):
        import torch
        B = x.shape[0]
        return torch.randn(B, 14)

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def parameters(self):
        return iter([])

    def state_dict(self):
        return {}


def test_bridge_returns_14_floats():
    """Mock Rad-DINO + head -> bridge returns 14 probabilities."""
    import torch
    mock_probs = np.random.rand(14).astype(np.float32)

    with patch("inference_bridge._HOLDER") as mock_holder, \
         patch("inference_bridge.infer") as mock_infer, \
         patch("inference_bridge.Path") as mock_path_cls:
        mock_holder._loaded = True
        mock_holder._warmed = True
        mock_holder.backbone = _MockLoRA()
        mock_holder.head = _MockHead()
        mock_holder.thresholds = {f"class_{i}": 0.5 for i in range(14)}

        mock_infer.CLASSES_14 = [f"class_{i}" for i in range(14)]
        mock_infer.predict.return_value = mock_probs

        # Mock Path.exists() to return True
        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_cls.return_value = mock_path_instance

        import inference_bridge
        result = inference_bridge.run_inference("/fake/path.png")

    assert len(result["probs"]) == 14
    assert len(result["preds"]) == 14
    for name, p in result["probs"].items():
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0


def test_bridge_model_status():
    """model_status returns dict with expected keys."""
    import inference_bridge
    status = inference_bridge.model_status()
    assert "loaded" in status
    assert "warmed" in status
    assert "ckpt_tag" in status
    assert "device" in status
