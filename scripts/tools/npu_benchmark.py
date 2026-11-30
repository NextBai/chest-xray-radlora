"""NPU inference boundary research (user-approved 2026-06-29).

The workstation has an Intel AI Boost NPU (detected via OpenVINO:
core.available_devices == ['CPU', 'GPU', 'NPU']). This script benchmarks
whether the downstream heads (MLPProbe / AttentionPoolProbe) can be offloaded
to NPU for inference — freeing the RTX 5090 for training.

Research questions:
  1. Can each head export to ONNX? (AttentionPool uses SDPA — a known edge.)
  2. Which OpenVINO devices compile + run each head?
  3. NPU vs CPU vs RTX 5090 latency for head inference.

Random weights are fine — inference latency is weight-independent. dropout=0
so eval is deterministic. Use --skip-gpu while the LoRA experiment holds the
RTX 5090; run the full benchmark (with GPU) after it finishes.

Output: cache/npu_benchmark.json

Usage:
  python scripts/tools/npu_benchmark.py --batch 4 --skip-gpu      # smoke (no GPU contention)
  python scripts/tools/npu_benchmark.py                            # full (after experiment)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from config import RESULTS_DIR, EMBED_DIM, NUM_CLASSES
from models.head import MLPProbe, AttentionPoolProbe

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _bench_torch_gpu(model, x, n_warm, n_iter):
    """RTX 5090 PyTorch bf16 latency (ms)."""
    model.eval().to("cuda")
    x = x.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_warm):
            _ = model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_iter):
            _ = model(x)
        torch.cuda.synchronize()
    return (time.time() - t0) / n_iter * 1000


def _export_onnx(model, x, path):
    model.eval()
    torch.onnx.export(model, x, str(path), opset_version=17,
                      input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "B"}, "logits": {0: "B"}})


def _bench_openvino(onnx_path, device, n_warm, n_iter):
    """OpenVINO compile + inference latency (ms) on the given device."""
    import openvino as ov
    core = ov.Core()
    model = core.read_model(str(onnx_path))
    compiled = core.compile_model(model, device)
    infer = compiled.create_infer_request()
    x = np.random.randn(*model.input(0).shape).astype(np.float32)
    for _ in range(n_warm):
        infer.infer_inputs({0: x})
    t0 = time.time()
    for _ in range(n_iter):
        infer.infer_inputs({0: x})
    return (time.time() - t0) / n_iter * 1000


def _head_factory(name):
    if name == "mlp":
        return MLPProbe(EMBED_DIM, 512, NUM_CLASSES, dropout=0.0), (EMBED_DIM,)
    if name == "attnpool":
        return AttentionPoolProbe(EMBED_DIM, num_heads=8, num_classes=NUM_CLASSES,
                                  hidden=512, dropout=0.0), (144, EMBED_DIM)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="+", default=["mlp", "attnpool"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--skip-gpu", action="store_true",
                    help="skip RTX 5090 torch benchmark (use while experiment runs)")
    args = ap.parse_args()

    import openvino as ov
    core = ov.Core()
    devices = core.available_devices
    logger.info(f"OpenVINO {ov.__version__}  devices: {devices}")

    results = {"openvino_version": ov.__version__, "devices": devices,
               "batch": args.batch, "skip_gpu": args.skip_gpu, "heads": {}}
    onnx_dir = RESULTS_DIR / "onnx"
    onnx_dir.mkdir(exist_ok=True)

    for head_name in args.heads:
        logger.info(f"\n=== {head_name} (batch={args.batch}) ===")
        model, feat_shape = _head_factory(head_name)
        x = torch.randn(args.batch, *feat_shape)
        head_res: dict = {"batch": args.batch}

        if not args.skip_gpu:
            try:
                ms = _bench_torch_gpu(model, x, n_warm=5, n_iter=args.iterations)
                head_res["rtx5090_torch_bf16_ms"] = round(ms, 3)
                logger.info(f"  RTX 5090 (torch bf16): {ms:.3f} ms")
            except Exception as e:
                head_res["rtx5090_torch_bf16_ms"] = None
                head_res["rtx5090_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                logger.error(f"  RTX 5090 ERROR: {e}")

        onnx_path = onnx_dir / f"{head_name}_b{args.batch}.onnx"
        try:
            _export_onnx(model, x, onnx_path)
            head_res["onnx_export"] = "ok"
            logger.info(f"  ONNX export: {onnx_path.name}")
        except Exception as e:
            head_res["onnx_export"] = f"FAIL: {type(e).__name__}: {str(e)[:200]}"
            logger.info(f"  ONNX export FAIL: {type(e).__name__}: {str(e)[:200]}")
            results["heads"][head_name] = head_res
            continue

        for dev in devices:
            try:
                ms = _bench_openvino(onnx_path, dev, n_warm=5,
                                     n_iter=args.iterations)
                head_res[f"openvino_{dev}_ms"] = round(ms, 3)
                logger.info(f"  OpenVINO {dev}: {ms:.3f} ms")
            except Exception as e:
                head_res[f"openvino_{dev}_ms"] = None
                head_res[f"openvino_{dev}_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                logger.error(f"  OpenVINO {dev} ERROR: {type(e).__name__}: "
                      f"{str(e)[:200]}")

        results["heads"][head_name] = head_res

    out_path = RESULTS_DIR / "npu_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
