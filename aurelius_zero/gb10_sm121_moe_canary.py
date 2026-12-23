#!/usr/bin/env python3
"""Standalone GB10 sm_121 (<= 99 KiB SMEM) NVFP4 grouped-MoE verification & benchmark canary."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nvfp4_sim import (
    SM121_MAX_SMEM_BYTES,
    pack_e2m1_x2,
    quantize_e2m1_rne,
    sm121_tile_smem_bytes,
    swizzle_sf_32_4_4,
    unpack_e2m1_x2,
)

TILES = [
    ("prefill_optimal", 128, 128, 128, 4, True, False),
    ("prefill_highk", 128, 128, 256, 2, True, False),
    ("mid_batch_moe", 64, 128, 128, 3, True, False),
    ("decode_w4a16", 16, 64, 128, 4, False, False),
    ("spec_decode_g8", 32, 64, 128, 3, False, False),
]


def check_tiles() -> dict:
    report = {}
    for name, bm, bn, bk, st, w4, ov in TILES:
        nb = sm121_tile_smem_bytes(bm, bn, bk, st, w4a4=w4, overlap_epilogue=ov)
        assert nb <= SM121_MAX_SMEM_BYTES, f"sm_121 SMEM overflow for {name}: {nb} > {SM121_MAX_SMEM_BYTES}"
        report[name] = {"tile": f"{bm}x{bn}x{bk}_S{st}", "smem_kib": round(nb / 1024.0, 2), "ok": True}
    return report


def run_self_test() -> dict:
    tiles = check_tiles()
    x = quantize_e2m1_rne(torch.randn(16, 64) * 2.5)
    assert torch.equal(x, unpack_e2m1_x2(pack_e2m1_x2(x)))
    sw = swizzle_sf_32_4_4(torch.randn(128, 8))
    assert sw.numel() == 128 * 8
    out = {"GB10_SM121_CANARY_SELF_TEST": "PASS", "max_smem_kib": 99.0, "tiles": tiles}
    print(json.dumps(out))
    return out


def run_cuda_bench(out_json: Path | None) -> dict:
    assert torch.cuda.is_available(), "CUDA required for GPU benchmark"
    tiles = check_tiles()
    dev = torch.device("cuda")
    M, K, N = 4096, 2048, 2048
    a_bf16 = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b_bf16 = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        _ = a_bf16 @ b_bf16
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = a_bf16 @ b_bf16
    torch.cuda.synchronize()
    bf16_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    bf16_tflops = (2.0 * M * K * N) / (bf16_ms * 1e-3) / 1e12
    res = {
        "device": torch.cuda.get_device_name(0),
        "tiles": tiles,
        "bf16_gemm_ms": round(bf16_ms, 4),
        "bf16_gemm_tflops": round(bf16_tflops, 2),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-cuda", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.bench_cuda:
        run_cuda_bench(args.out_json)
        return
    run_self_test()


if __name__ == "__main__":
    main()
