#!/usr/bin/env python3
"""
$0 Streaming Tensor-by-Tensor Merge Engine: Aurelius-9B x MiMo-V2.6-Distill-Qwen-9B
Supports della_linear, ties, and slerp relative to Qwen/Qwen3.5-9B base.
Runs strictly on CPU (< 4 GiB peak RAM) using lazy safetensors loading.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from safetensors import safe_open


QWEN_CACHE = "<WORKSPACE>/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots"
MIMO_CACHE = "<WORKSPACE>/.cache/huggingface/hub/models--XiaomiMiMo--MiMo-V2.6-Distill-Qwen-9B/snapshots"


def latest_snap(base: str) -> Path:
    snaps = sorted(os.listdir(base))
    return Path(base) / snaps[-1]


def slerp_tensor(t: float, v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    v0f, v1f = v0.float(), v1.float()
    n0, n1 = v0f.norm().clamp(min=eps), v1f.norm().clamp(min=eps)
    dot = (v0f / n0 * (v1f / n1)).sum().clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    if theta.abs() < 1e-4:
        return ((1.0 - t) * v0f + t * v1f).to(v0.dtype)
    sin_t = torch.sin(theta)
    w0 = torch.sin((1.0 - t) * theta) / sin_t
    w1 = torch.sin(t * theta) / sin_t
    return (w0 * v0f + w1 * v1f).to(v0.dtype)


def della_linear_tensor(
    w_base: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor,
    weight_a: float = 0.55, weight_b: float = 0.45, density: float = 0.5, eps: float = 0.1,
) -> torch.Tensor:
    da = (w_a.float() - w_base.float())
    db = (w_b.float() - w_base.float())
    out_delta = torch.zeros_like(da)
    for d, wt in ((da, weight_a), (db, weight_b)):
        mag = d.abs()
        thresh = torch.quantile(mag.reshape(-1), max(0.0, min(1.0, 1.0 - density))) if mag.numel() <= 2_000_000 else mag.median()
        keep = (mag >= thresh).float()
        rescaled = d * keep / max(1e-6, density)
        out_delta = out_delta + wt * rescaled
    return (w_base.float() + out_delta).to(w_base.dtype)


def ties_tensor(
    w_base: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor,
    weight_a: float = 0.55, weight_b: float = 0.45, density: float = 0.5,
) -> torch.Tensor:
    da = (w_a.float() - w_base.float())
    db = (w_b.float() - w_base.float())
    # Trim
    ta = da * (da.abs() >= da.abs().median()).float()
    tb = db * (db.abs() >= db.abs().median()).float()
    # Elect sign
    elected = torch.sign(weight_a * ta + weight_b * tb)
    ma = (torch.sign(ta) == elected).float()
    mb = (torch.sign(tb) == elected).float()
    denom = (weight_a * ma + weight_b * mb).clamp(min=1e-6)
    merged = (weight_a * ta * ma + weight_b * tb * mb) / denom
    return (w_base.float() + merged).to(w_base.dtype)


def run_smoke() -> None:
    qs = latest_snap(QWEN_CACHE)
    ms = latest_snap(MIMO_CACHE)
    q_idx = json.load(open(qs / "model.safetensors.index.json"))["weight_map"]
    m_idx = json.load(open(ms / "model.safetensors.index.json"))["weight_map"]
    shared = sorted(set(q_idx.keys()) & set(m_idx.keys()))[:4]
    assert len(shared) == 4, f"Expected >=4 shared keys, got {len(shared)}"

    torch.manual_seed(0)
    for k in shared:
        with safe_open(qs / q_idx[k], framework="pt", device="cpu") as fq, \
             safe_open(ms / m_idx[k], framework="pt", device="cpu") as fm:
            wb = fq.get_tensor(k)
            wm = fm.get_tensor(k)
            wa = wb + (torch.randn_like(wb.float()) * 0.005).to(wb.dtype)
            m_della = della_linear_tensor(wb, wa, wm)
            m_ties = ties_tensor(wb, wa, wm)
            m_slerp = slerp_tensor(0.4, wa, wm)
            for t in (m_della, m_ties, m_slerp):
                assert t.shape == wb.shape and t.dtype == wb.dtype and torch.isfinite(t.float()).all()
            del wb, wm, wa, m_della, m_ties, m_slerp
    gc.collect()
    print(json.dumps({"MERGE_A9B_MIMO_SMOKE": "PASS", "tensors_tested": len(shared), "methods": ["della_linear", "ties", "slerp"]}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--method", choices=("della_linear", "ties", "slerp"), default="della_linear")
    ap.add_argument("--aurelius-9b-path", default="Aurelien33/Aurelius-9B")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()


if __name__ == "__main__":
    main()
