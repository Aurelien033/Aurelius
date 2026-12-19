#!/usr/bin/env python3
"""
GB10 Blackwell (sm_121) FP8 / Grouped-MM / NVFP4 / MXFP8 Canary.

Compares:
  - BF16 F.linear (FWD and FWD+BWD)
  - Legacy eager _FP8LinearFn (from train_4b_a1b.py, replicated read-only)
  - torch.compile rowwise _scaled_mm (FWD)
  - Single-pass fused Triton rowwise/colwise-T FP8 + rowwise torch._scaled_mm
    (TritonFP8LinearFn, fast_accum=False and fast_accum=True)

Also probes:
  - torch._scaled_grouped_mm vs F.grouped_mm (BF16) on 28 experts (28, 2048, 1024), M_total=8192
  - Blackwell sm_121 NVFP4 / MXFP8 (torch._scaled_mm_v2, F.scaled_mm, float4_e2m1fn_x2, float8_e8m0fnu)
  - Numerical & gradient parity + 5-step toy 2-layer AdamW loss parity

Safety invariants:
  - Peak CUDA memory strictly < 1.8 GiB.
  - Interleaved round-robin A/B CUDA event timing to cancel co-resident GPU jitter.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

REPORT_PATH = Path("/home/aurelien033/Aurelius/docs/reports/gb10_fp8_blackwell_canary_20261218.json")
FP8_MAX = 448.0
MAX_VRAM_GIB = 1.8


def _track_peak(state: Dict[str, float]) -> float:
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    if peak_gib > state["max_peak_gib"]:
        state["max_peak_gib"] = peak_gib
    if peak_gib >= MAX_VRAM_GIB:
        raise RuntimeError(f"Peak CUDA VRAM exceeded {MAX_VRAM_GIB:.2f} GiB safety cap: {peak_gib:.3f} GiB")
    return peak_gib


# ---------------------------------------------------------------------------
# 1. Legacy eager FP8 baseline (mirrors train_4b_a1b.py lines 161-215)
# ---------------------------------------------------------------------------
def _legacy_fp8_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().max().float().clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.float32).reshape(1)
    x_fp8 = (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


def _can_fp8(x: torch.Tensor, w: torch.Tensor) -> bool:
    if not x.is_cuda or x.shape[0] == 0:
        return False
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        return False
    return (
        (x.shape[0] % 16 == 0)
        and (x.shape[1] % 16 == 0)
        and (w.shape[0] % 16 == 0)
        and (w.shape[1] % 16 == 0)
    )


class LegacyFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        ctx.save_for_backward(x, weight, bias)
        x_2d = x.reshape(-1, x.shape[-1])
        if _can_fp8(x_2d, weight):
            x_fp8, sx = _legacy_fp8_quantize(x_2d)
            w_fp8, sw = _legacy_fp8_quantize(weight)
            out = torch._scaled_mm(
                x_fp8, w_fp8.contiguous().t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16
            )
            out = out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)
            if bias is not None:
                out = out + bias.to(out.dtype)
            return out
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            if _can_fp8(g_2d, weight.t()):
                g_fp8, sg = _legacy_fp8_quantize(g_2d)
                wt_fp8, swt = _legacy_fp8_quantize(weight.t().contiguous())
                gx = torch._scaled_mm(
                    g_fp8, wt_fp8.contiguous().t(), scale_a=sg, scale_b=swt, out_dtype=torch.bfloat16
                )
                grad_x = gx.reshape_as(x).to(x.dtype)
            else:
                grad_x = (g_2d @ weight).reshape_as(x)
        if ctx.needs_input_grad[1]:
            if _can_fp8(g_2d.t().contiguous(), x_2d.t()):
                gt_fp8, sgt = _legacy_fp8_quantize(g_2d.t().contiguous())
                xt_fp8, sxt = _legacy_fp8_quantize(x_2d.t().contiguous())
                grad_w = torch._scaled_mm(
                    gt_fp8, xt_fp8.contiguous().t(), scale_a=sgt, scale_b=sxt, out_dtype=torch.bfloat16
                ).to(weight.dtype)
            else:
                grad_w = g_2d.t() @ x_2d
        if bias is not None and ctx.needs_input_grad[2]:
            grad_b = g_2d.sum(dim=0).to(bias.dtype)
        return grad_x, grad_w, grad_b


# ---------------------------------------------------------------------------
# 2. Fused Triton Rowwise FP8 Quantizer (single-pass for K <= 4096)
# ---------------------------------------------------------------------------
@triton.jit
def _rowwise_fp8_quant_singlepass_kernel(
    X_ptr,
    Y_ptr,
    Scale_ptr,
    stride_xm,
    stride_ym,
    K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(X_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    amax = tl.maximum(amax, 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Y_ptr + row * stride_ym + offs_k, q, mask=mask)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _rowwise_fp8_quant_multipass_kernel(
    X_ptr,
    Y_ptr,
    Scale_ptr,
    stride_xm,
    stride_ym,
    K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    row_x_ptr = X_ptr + row * stride_xm
    amax = tl.zeros([], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        x = tl.load(row_x_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    amax = tl.maximum(amax, 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    row_y_ptr = Y_ptr + row * stride_ym
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        x = tl.load(row_x_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row_y_ptr + offs_k, q, mask=mask)
    tl.store(Scale_ptr + row, scale)


def triton_rowwise_fp8_quant(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass fused Triton rowwise FP8 E4M3 quantizer for K <= 4096.
    Reads x once, computes per-row amax/448.0, writes (M, K) fp8 + (M, 1) fp32 scale.
    """
    if not x.is_contiguous():
        x = x.contiguous()
    M, K = x.shape
    y = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    if K <= 4096:
        BLOCK_K = max(16, triton.next_power_of_2(K))
        num_warps = 4 if BLOCK_K <= 1024 else 8
        _rowwise_fp8_quant_singlepass_kernel[(M,)](
            x,
            y,
            scale,
            x.stride(0),
            y.stride(0),
            K,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
        )
    else:
        BLOCK_K = 2048
        _rowwise_fp8_quant_multipass_kernel[(M,)](
            x,
            y,
            scale,
            x.stride(0),
            y.stride(0),
            K,
            BLOCK_K=BLOCK_K,
            num_warps=8,
        )
    return y, scale


# ---------------------------------------------------------------------------
# 3. Fused Triton Transposed Colwise FP8 Quantizer (no eager .t().contiguous())
# ---------------------------------------------------------------------------
@triton.jit
def _colwise_fp8_quant_t_kernel(
    X_ptr,
    YT_ptr,
    Scale_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_ytk,
    stride_ytm,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Reads X (M, K), computes per-column amax across M, and writes
    YT (K, M) contiguous float8_e4m3fn + Scale (K, 1) float32.
    No eager .t().contiguous() materialization.
    """
    pid_k = tl.program_id(0)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    # Pass 1: per-column amax across M (coalesced loads along K)
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        tile = tl.load(ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(tile), axis=0))

    amax = tl.maximum(amax, 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    tl.store(Scale_ptr + offs_k, scale, mask=mask_k)

    # Pass 2: quantize and store transposed tile to YT (K, M) (coalesced stores along M)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        q = tl.clamp(tile * inv_scale[None, :], -448.0, 448.0).to(tl.float8e4nv)
        q_t = tl.trans(q)  # (BLOCK_K, BLOCK_M)
        y_ptrs = YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm
        tl.store(y_ptrs, q_t, mask=mask_k[:, None] & mask_m[None, :])


@triton.jit
def _colwise_amax_stage1_kernel(
    X_ptr,
    PartialMax_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_pm_s,
    M_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    m_start = pid_s * M_PER_SPLIT
    m_end = tl.minimum(m_start + M_PER_SPLIT, M)
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for m0 in range(m_start, m_end, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m_end
        ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        tile = tl.load(ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(tile), axis=0))
    tl.store(PartialMax_ptr + pid_s * stride_pm_s + offs_k, amax, mask=mask_k)


@triton.jit
def _colwise_quant_t_stage2_kernel(
    X_ptr,
    PartialMax_ptr,
    YT_ptr,
    Scale_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_pm_s,
    stride_ytk,
    stride_ytm,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Parallel 2D tile kernel: reduces NUM_SPLITS partial amax values (cached in L2),
    loads (BLOCK_M, BLOCK_K) tile, quantizes to FP8 E4M3, transposes, and stores
    coalesced to YT (K, M). Zero eager .t().contiguous() materialization.
    """
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_k = offs_k < K
    mask_m = offs_m < M

    # Reduce NUM_SPLITS partial column maxes
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        pm = tl.load(PartialMax_ptr + s * stride_pm_s + offs_k, mask=mask_k, other=0.0)
        amax = tl.maximum(amax, pm)

    amax = tl.maximum(amax, 1e-12)
    inv_scale = 448.0 / amax
    if pid_m == 0:
        tl.store(Scale_ptr + offs_k, amax * (1.0 / 448.0), mask=mask_k)

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
    q = tl.clamp(tile * inv_scale[None, :], -448.0, 448.0).to(tl.float8e4nv)
    q_t = tl.trans(q)  # (BLOCK_K, BLOCK_M)
    y_ptrs = YT_ptr + offs_k[:, None] * stride_ytk + offs_m[None, :] * stride_ytm
    tl.store(y_ptrs, q_t, mask=mask_k[:, None] & mask_m[None, :])


def triton_colwise_fp8_quant_t(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused parallel 2-stage Triton colwise-quantize-and-transpose:
    (M, K) BF16/FP16/FP32 -> ((K, M) contiguous float8_e4m3fn, (K, 1) float32 scale).
    Saturates all SMs via split-M reduction + 2D tiled transposed write.
    """
    if not x.is_contiguous():
        x = x.contiguous()
    M, K = x.shape
    y_t = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((K, 1), device=x.device, dtype=torch.float32)

    if M <= 2048:
        BLOCK_K = 64
        BLOCK_M = 64
        grid = (triton.cdiv(K, BLOCK_K),)
        _colwise_fp8_quant_t_kernel[grid](
            x,
            y_t,
            scale,
            M,
            K,
            x.stride(0),
            x.stride(1),
            y_t.stride(0),
            y_t.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    else:
        BLOCK_K = 64
        BLOCK_M = 64
        NUM_SPLITS = 16
        m_per_split = triton.cdiv(M, NUM_SPLITS)
        # Align m_per_split to BLOCK_M
        m_per_split = triton.cdiv(m_per_split, BLOCK_M) * BLOCK_M
        partial_max = torch.empty((NUM_SPLITS, K), device=x.device, dtype=torch.float32)
        grid1 = (triton.cdiv(K, BLOCK_K), NUM_SPLITS)
        _colwise_amax_stage1_kernel[grid1](
            x,
            partial_max,
            M,
            K,
            x.stride(0),
            x.stride(1),
            partial_max.stride(0),
            M_PER_SPLIT=m_per_split,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        grid2 = (triton.cdiv(K, BLOCK_K), triton.cdiv(M, BLOCK_M))
        _colwise_quant_t_stage2_kernel[grid2](
            x,
            partial_max,
            y_t,
            scale,
            M,
            K,
            x.stride(0),
            x.stride(1),
            partial_max.stride(0),
            y_t.stride(0),
            y_t.stride(1),
            NUM_SPLITS=NUM_SPLITS,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    return y_t, scale


# ---------------------------------------------------------------------------
# 4. TritonFP8LinearFn (rowwise torch._scaled_mm for FWD, dX, dW)
# ---------------------------------------------------------------------------
class TritonFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        use_fast_accum: bool = False,
    ):
        ctx.use_fast_accum = use_fast_accum
        ctx.save_for_backward(x, weight, bias)
        x_2d = x.reshape(-1, x.shape[-1])
        if _can_fp8(x_2d, weight):
            x_fp8, sx = triton_rowwise_fp8_quant(x_2d)
            w_fp8, sw = triton_rowwise_fp8_quant(weight)
            out = torch._scaled_mm(
                x_fp8,
                w_fp8.t(),
                scale_a=sx,
                scale_b=sw.t(),
                out_dtype=torch.bfloat16,
                use_fast_accum=use_fast_accum,
            )
            out = out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)
            if bias is not None:
                out = out + bias.to(out.dtype)
            return out
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        use_fast_accum = ctx.use_fast_accum
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            if _can_fp8(g_2d, weight.t()):
                g_fp8, sg = triton_rowwise_fp8_quant(g_2d)
                wt_fp8, swt = triton_colwise_fp8_quant_t(weight)
                gx = torch._scaled_mm(
                    g_fp8,
                    wt_fp8.t(),
                    scale_a=sg,
                    scale_b=swt.t(),
                    out_dtype=torch.bfloat16,
                    use_fast_accum=use_fast_accum,
                )
                grad_x = gx.reshape_as(x).to(x.dtype)
            else:
                grad_x = (g_2d @ weight).reshape_as(x)
        if ctx.needs_input_grad[1]:
            if _can_fp8(g_2d.t(), x_2d.t()):
                gt_fp8, sgt = triton_colwise_fp8_quant_t(g_2d)
                xt_fp8, sxt = triton_colwise_fp8_quant_t(x_2d)
                grad_w = torch._scaled_mm(
                    gt_fp8,
                    xt_fp8.t(),
                    scale_a=sgt,
                    scale_b=sxt.t(),
                    out_dtype=torch.bfloat16,
                    use_fast_accum=use_fast_accum,
                ).to(weight.dtype)
            else:
                grad_w = g_2d.t() @ x_2d
        if bias is not None and ctx.needs_input_grad[2]:
            grad_b = g_2d.sum(dim=0).to(bias.dtype)
        return grad_x, grad_w, grad_b, None


def _compile_rowwise_fp8_fwd(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    sx = (x.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)) / FP8_MAX
    sw = (w.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)) / FP8_MAX
    x_fp8 = (x.float() / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w_fp8 = (w.float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return torch._scaled_mm(
        x_fp8, w_fp8.t(), scale_a=sx, scale_b=sw.t(), out_dtype=torch.bfloat16, use_fast_accum=True
    )


# ---------------------------------------------------------------------------
# 5. Interleaved A/B CUDA Event Benchmark Harness
# ---------------------------------------------------------------------------
def _summarize_ms(times_ms: List[float], flops: float) -> Dict[str, float]:
    s = sorted(times_ms)
    n = len(s)
    med = statistics.median(s)
    mean = statistics.fmean(s)
    mn = s[0]
    p90 = s[min(n - 1, int(math.floor(0.9 * n)))]
    return {
        "median_ms": round(med, 4),
        "mean_ms": round(mean, 4),
        "min_ms": round(mn, 4),
        "p90_ms": round(p90, 4),
        "tflops_median": round((flops / (med * 1e-3)) / 1e12, 2),
        "samples": n,
    }


def bench_interleaved(
    variants: Dict[str, Callable[[], Any]],
    flops: float,
    warmup: int = 8,
    rounds: int = 24,
    vram_state: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, float]]:
    # Warmup each variant first
    for name, fn in variants.items():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    if vram_state is not None:
        _track_peak(vram_state)

    results: Dict[str, List[float]] = {name: [] for name in variants}
    names = list(variants.keys())

    # Round-robin interleaved timing with rotated starting order each round
    for r in range(rounds):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            variants[name]()
            end.record()
            end.synchronize()
            results[name].append(float(start.elapsed_time(end)))

    if vram_state is not None:
        _track_peak(vram_state)

    return {name: _summarize_ms(ts, flops) for name, ts in results.items()}


def run_linear_shape_benchmarks(
    M: int, K: int, N: int, vram_state: Dict[str, float]
) -> Dict[str, Any]:
    torch.manual_seed(42)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    grad_out = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)

    # FWD flops = 2*M*K*N; FWD+BWD flops = 6*M*K*N
    flops_fwd = 2.0 * M * K * N
    flops_fwdbwd = 6.0 * M * K * N

    # Prepare torch.compile rowwise FWD
    compiled_fwd_fn = None
    compile_error = None
    try:
        compiled_fwd_fn = torch.compile(_compile_rowwise_fp8_fwd, fullgraph=False)
        # Warm compile outside timing
        for _ in range(3):
            _ = compiled_fwd_fn(x, w)
        torch.cuda.synchronize()
    except Exception as e:
        compile_error = f"{type(e).__name__}: {e}"
        compiled_fwd_fn = None

    # --- Forward benchmarks (interleaved) ---
    fwd_variants: Dict[str, Callable[[], Any]] = {
        "bf16_linear": lambda: F.linear(x, w, None),
        "legacy_fp8_eager": lambda: LegacyFP8LinearFn.apply(x, w, None),
        "triton_fp8_fa_false": lambda: TritonFP8LinearFn.apply(x, w, None, False),
        "triton_fp8_fa_true": lambda: TritonFP8LinearFn.apply(x, w, None, True),
    }
    if compiled_fwd_fn is not None:
        fwd_variants["compile_rowwise_fp8"] = lambda: compiled_fwd_fn(x, w)

    # Also measure raw _scaled_mm (pre-quantized) for reference ceiling
    xq_r, sx_r = triton_rowwise_fp8_quant(x)
    wq_r, sw_r = triton_rowwise_fp8_quant(w)
    wt_r = wq_r.t()
    sw_rt = sw_r.t()
    fwd_variants["raw_scaled_mm_rowwise_fa_true"] = lambda: torch._scaled_mm(
        xq_r, wt_r, scale_a=sx_r, scale_b=sw_rt, out_dtype=torch.bfloat16, use_fast_accum=True
    )

    fwd_stats = bench_interleaved(fwd_variants, flops_fwd, warmup=8, rounds=24, vram_state=vram_state)
    bf16_fwd_ms = fwd_stats["bf16_linear"]["median_ms"]
    for k, v in fwd_stats.items():
        v["speedup_vs_bf16"] = round(bf16_fwd_ms / v["median_ms"], 3)

    # --- Quant kernel micro-breakdown (interleaved) ---
    quant_variants: Dict[str, Callable[[], Any]] = {
        "triton_rowwise_quant_x": lambda: triton_rowwise_fp8_quant(x),
        "triton_rowwise_quant_w": lambda: triton_rowwise_fp8_quant(w),
        "triton_colwise_quant_t_w": lambda: triton_colwise_fp8_quant_t(w),
        "triton_colwise_quant_t_x": lambda: triton_colwise_fp8_quant_t(x),
    }
    quant_stats_raw = bench_interleaved(quant_variants, 1.0, warmup=6, rounds=20, vram_state=vram_state)
    quant_stats = {
        k: {
            "median_ms": v["median_ms"],
            "mean_ms": v["mean_ms"],
            "min_ms": v["min_ms"],
        }
        for k, v in quant_stats_raw.items()
    }

    del xq_r, sx_r, wq_r, sw_r, wt_r, sw_rt

    # --- FWD + BWD benchmarks (interleaved) ---
    def _fwdbwd_bf16():
        x_in = x.detach().requires_grad_(True)
        w_in = w.detach().requires_grad_(True)
        y = F.linear(x_in, w_in, None)
        y.backward(grad_out)

    def _fwdbwd_legacy():
        x_in = x.detach().requires_grad_(True)
        w_in = w.detach().requires_grad_(True)
        y = LegacyFP8LinearFn.apply(x_in, w_in, None)
        y.backward(grad_out)

    def _fwdbwd_triton(fast_accum: bool):
        x_in = x.detach().requires_grad_(True)
        w_in = w.detach().requires_grad_(True)
        y = TritonFP8LinearFn.apply(x_in, w_in, None, fast_accum)
        y.backward(grad_out)

    fwdbwd_variants: Dict[str, Callable[[], Any]] = {
        "bf16_linear": _fwdbwd_bf16,
        "legacy_fp8_eager": _fwdbwd_legacy,
        "triton_fp8_fa_false": lambda: _fwdbwd_triton(False),
        "triton_fp8_fa_true": lambda: _fwdbwd_triton(True),
    }

    fwdbwd_stats = bench_interleaved(
        fwdbwd_variants, flops_fwdbwd, warmup=6, rounds=20, vram_state=vram_state
    )
    bf16_fb_ms = fwdbwd_stats["bf16_linear"]["median_ms"]
    for k, v in fwdbwd_stats.items():
        v["speedup_vs_bf16"] = round(bf16_fb_ms / v["median_ms"], 3)

    del x, w, grad_out
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "shape": {"M": M, "K": K, "N": N},
        "compile_error": compile_error,
        "fwd": fwd_stats,
        "fwdbwd": fwdbwd_stats,
        "quant_breakdown_ms": quant_stats,
    }


# ---------------------------------------------------------------------------
# 6. Probe torch._scaled_grouped_mm vs F.grouped_mm (BF16)
# ---------------------------------------------------------------------------
def probe_grouped_mm(vram_state: Dict[str, float]) -> Dict[str, Any]:
    E, K, N = 28, 2048, 1024
    M_total = 8192
    out: Dict[str, Any] = {
        "experts": E,
        "K": K,
        "N": N,
        "M_total": M_total,
        "bf16_grouped_mm": None,
        "scaled_grouped_mm_attempts": [],
    }

    # Build evenly divisible-by-16 token offsets summing to M_total (8192)
    # 8192 / 16 = 512 chunks of 16 across 28 experts -> 18*16=288 for first 20, 19*16=304 for last 8?
    # 20*288 + 8*304 = 5760 + 2432 = 8192!
    counts = [288] * 20 + [304] * 8
    assert sum(counts) == M_total and len(counts) == E
    offs = torch.cumsum(torch.tensor(counts, device="cuda", dtype=torch.int32), dim=0, dtype=torch.int32)

    a = torch.randn((M_total, K), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((E, K, N), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    flops = 2.0 * M_total * K * N

    try:
        bf16_stats = bench_interleaved(
            {"bf16_grouped_mm": lambda: F.grouped_mm(a, b, offs=offs)},
            flops,
            warmup=6,
            rounds=16,
            vram_state=vram_state,
        )
        out["bf16_grouped_mm"] = bf16_stats["bf16_grouped_mm"]
        bf16_ms = bf16_stats["bf16_grouped_mm"]["median_ms"]
    except Exception as e:
        out["bf16_grouped_mm"] = {"error": f"{type(e).__name__}: {e}"}
        bf16_ms = None

    # Pre-quantize FP8 operands for grouped_mm attempts
    a_fp8, sa_row = triton_rowwise_fp8_quant(a)
    # b is (E, K, N); we want column-major (K, N) per expert -> store b_nk (E, N, K) then transpose(-1, -2)
    b_nk = torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    b_nk_fp8 = torch.empty_like(b_nk, dtype=torch.float8_e4m3fn)
    sb_row = torch.empty((E, N), device="cuda", dtype=torch.float32)
    for e in range(E):
        qe, se = triton_rowwise_fp8_quant(b_nk[e])
        b_nk_fp8[e].copy_(qe)
        sb_row[e].copy_(se.squeeze(-1))

    sa_tensor = torch.ones((1,), device="cuda", dtype=torch.float32)
    sb_tensor = torch.ones((1,), device="cuda", dtype=torch.float32)
    sa_expert = torch.ones((E,), device="cuda", dtype=torch.float32)
    sb_expert = torch.ones((E,), device="cuda", dtype=torch.float32)

    attempts = [
        (
            "rowwise_scales_M1_EN",
            lambda: torch._scaled_grouped_mm(
                a_fp8,
                b_nk_fp8.transpose(-1, -2),
                sa_row.squeeze(-1),
                sb_row,
                offs=offs,
                out_dtype=torch.bfloat16,
            ),
        ),
        (
            "rowwise_scales_M1_E1N",
            lambda: torch._scaled_grouped_mm(
                a_fp8,
                b_nk_fp8.transpose(-1, -2),
                sa_row,
                sb_row.unsqueeze(1),
                offs=offs,
                out_dtype=torch.bfloat16,
            ),
        ),
        (
            "rowwise_scales_M_EN_fast_accum",
            lambda: torch._scaled_grouped_mm(
                a_fp8,
                b_nk_fp8.transpose(-1, -2),
                sa_row.squeeze(-1),
                sb_row,
                offs=offs,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            ),
        ),
        (
            "tensorwise_scales_1_1",
            lambda: torch._scaled_grouped_mm(
                a_fp8,
                b_nk_fp8.transpose(-1, -2),
                sa_tensor,
                sb_tensor,
                offs=offs,
                out_dtype=torch.bfloat16,
            ),
        ),
        (
            "per_expert_scales_E_E",
            lambda: torch._scaled_grouped_mm(
                a_fp8,
                b_nk_fp8.transpose(-1, -2),
                sa_expert,
                sb_expert,
                offs=offs,
                out_dtype=torch.bfloat16,
            ),
        ),
    ]

    for label, fn in attempts:
        try:
            ref = fn()
            torch.cuda.synchronize()
            stats = bench_interleaved(
                {label: fn}, flops, warmup=6, rounds=16, vram_state=vram_state
            )[label]
            if bf16_ms is not None:
                stats["speedup_vs_bf16"] = round(bf16_ms / stats["median_ms"], 3)
            out["scaled_grouped_mm_attempts"].append(
                {"mode": label, "supported": True, "out_shape": list(ref.shape), "stats": stats}
            )
            del ref
        except Exception as e:
            out["scaled_grouped_mm_attempts"].append(
                {"mode": label, "supported": False, "error": f"{type(e).__name__}: {e}"}
            )

    del a, b, b_nk, a_fp8, b_nk_fp8, sa_row, sb_row, offs
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 7. Probe Blackwell sm_121 NVFP4 / MXFP8
# ---------------------------------------------------------------------------
def probe_blackwell_nvfp4_mxfp8(vram_state: Dict[str, float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "dtypes": {},
        "f_scaled_mm_signature": None,
        "scaling_types": [],
        "swizzle_types": [],
        "scaled_mm_v2_tests": [],
        "f_scaled_mm_tests": [],
    }
    for dt_name in ["float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float4_e2m1fn_x2"]:
        out["dtypes"][dt_name] = hasattr(torch, dt_name)

    if hasattr(F, "scaled_mm"):
        out["f_scaled_mm_signature"] = str(inspect.signature(F.scaled_mm))
    scaling_enum = getattr(F, "_ScalingType", None) or getattr(F, "ScalingType", None)
    if scaling_enum is not None:
        out["scaling_types"] = list(scaling_enum.__members__.keys()) if hasattr(scaling_enum, "__members__") else [k for k in dir(scaling_enum) if not k.startswith("_")]
    swizzle_enum = getattr(F, "_SwizzleType", None) or getattr(F, "SwizzleType", None)
    if swizzle_enum is not None:
        out["swizzle_types"] = list(swizzle_enum.__members__.keys()) if hasattr(swizzle_enum, "__members__") else [k for k in dir(swizzle_enum) if not k.startswith("_")]

    M, K, N = 4096, 2048, 2048
    flops = 2.0 * M * K * N

    # BF16 reference on same shape for speedup comparisons
    a_bf16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    b_bf16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    bf16_ms = bench_interleaved(
        {"bf16": lambda: F.linear(a_bf16, b_bf16)}, flops, warmup=5, rounds=12, vram_state=vram_state
    )["bf16"]["median_ms"]
    out["bf16_ref_4096x2048x2048_ms"] = bf16_ms

    # Test 1: F.scaled_mm RowWise FP8
    if scaling_enum is not None:
        a_fp8, sa_r = triton_rowwise_fp8_quant(a_bf16)
        b_fp8, sb_r = triton_rowwise_fp8_quant(b_bf16)

        if hasattr(scaling_enum, "RowWise"):
            try:
                fn = lambda: F.scaled_mm(
                    a_fp8,
                    b_fp8.t(),
                    scale_a=sa_r,
                    scale_recipe_a=scaling_enum.RowWise,
                    scale_b=sb_r.t(),
                    scale_recipe_b=scaling_enum.RowWise,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=True,
                )
                _ = fn()
                torch.cuda.synchronize()
                st = bench_interleaved({"rowwise_fp8": fn}, flops, warmup=5, rounds=12, vram_state=vram_state)["rowwise_fp8"]
                st["speedup_vs_bf16"] = round(bf16_ms / st["median_ms"], 3)
                out["f_scaled_mm_tests"].append({"mode": "RowWise_FP8_fast_accum", "supported": True, "stats": st})
            except Exception as e:
                out["f_scaled_mm_tests"].append({"mode": "RowWise_FP8_fast_accum", "supported": False, "error": f"{type(e).__name__}: {e}"})

        # Test 2: MXFP8 (BlockWise1x32 + float8_e8m0fnu + SWIZZLE_32_4_4)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        b1x32 = getattr(scaling_enum, "BlockWise1x32", None)
        swz_32 = getattr(swizzle_enum, "SWIZZLE_32_4_4", None) if swizzle_enum is not None else None
        if e8m0 is not None and b1x32 is not None:
            try:
                # 1 scale per 32 elements along K -> shape (M, K // 32)
                sa_mx = torch.ones((M, K // 32), device="cuda", dtype=torch.uint8).view(e8m0)
                sb_mx = torch.ones((N, K // 32), device="cuda", dtype=torch.uint8).view(e8m0)
                # Fill with exponent 127 (= 2^0 = 1.0)
                sa_mx.view(torch.uint8).fill_(127)
                sb_mx.view(torch.uint8).fill_(127)

                def _try_mxfp8(swz):
                    return F.scaled_mm(
                        a_fp8,
                        b_fp8.t(),
                        scale_a=sa_mx,
                        scale_recipe_a=b1x32,
                        scale_b=sb_mx,
                        scale_recipe_b=b1x32,
                        swizzle_a=swz,
                        swizzle_b=swz,
                        output_dtype=torch.bfloat16,
                    )

                for swz_name, swz_val in [("no_swizzle", None), ("SWIZZLE_32_4_4", swz_32)]:
                    if swz_name == "SWIZZLE_32_4_4" and swz_val is None:
                        continue
                    try:
                        _ = _try_mxfp8(swz_val)
                        torch.cuda.synchronize()
                        st = bench_interleaved(
                            {f"mxfp8_{swz_name}": lambda s=swz_val: _try_mxfp8(s)},
                            flops,
                            warmup=5,
                            rounds=12,
                            vram_state=vram_state,
                        )[f"mxfp8_{swz_name}"]
                        st["speedup_vs_bf16"] = round(bf16_ms / st["median_ms"], 3)
                        out["f_scaled_mm_tests"].append(
                            {"mode": f"MXFP8_BlockWise1x32_{swz_name}", "supported": True, "stats": st}
                        )
                    except Exception as e:
                        out["f_scaled_mm_tests"].append(
                            {"mode": f"MXFP8_BlockWise1x32_{swz_name}", "supported": False, "error": f"{type(e).__name__}: {e}"}
                        )
            except Exception as e:
                out["f_scaled_mm_tests"].append(
                    {"mode": "MXFP8_setup", "supported": False, "error": f"{type(e).__name__}: {e}"}
                )

        # Test 3: NVFP4 (float4_e2m1fn_x2 + BlockWise1x16 + float8_e4m3fn scales + SWIZZLE_32_4_4)
        fp4_dt = getattr(torch, "float4_e2m1fn_x2", None)
        b1x16 = getattr(scaling_enum, "BlockWise1x16", None)
        if fp4_dt is not None and b1x16 is not None:
            try:
                # Packed 2 fp4 elements per byte -> shape (M, K//2)
                a_fp4 = torch.randint(0, 127, (M, K // 2), device="cuda", dtype=torch.uint8).view(fp4_dt)
                b_fp4 = torch.randint(0, 127, (N, K // 2), device="cuda", dtype=torch.uint8).view(fp4_dt)
                # BlockWise1x16 scales: (M, K // 16) in float8_e4m3fn + global tensorwise fp32 scale
                sa_b16 = torch.ones((M, K // 16), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
                sb_b16 = torch.ones((N, K // 16), device="cuda", dtype=torch.float32).to(torch.float8_e4m3fn)
                sa_glob = torch.ones((1,), device="cuda", dtype=torch.float32)
                sb_glob = torch.ones((1,), device="cuda", dtype=torch.float32)
                tw_rec = getattr(scaling_enum, "TensorWise", None)

                # Try both single-scale BlockWise1x16 and dual-scale [BlockWise1x16, TensorWise]
                nvfp4_candidates = [
                    (
                        "NVFP4_BlockWise1x16_single_no_swz",
                        lambda: F.scaled_mm(
                            a_fp4, b_fp4.t(),
                            scale_a=sa_b16, scale_recipe_a=b1x16,
                            scale_b=sb_b16, scale_recipe_b=b1x16,
                            output_dtype=torch.bfloat16,
                        ),
                    ),
                ]
                if swz_32 is not None:
                    nvfp4_candidates.append(
                        (
                            "NVFP4_BlockWise1x16_single_swz32",
                            lambda: F.scaled_mm(
                                a_fp4, b_fp4.t(),
                                scale_a=sa_b16, scale_recipe_a=b1x16,
                                scale_b=sb_b16, scale_recipe_b=b1x16,
                                swizzle_a=swz_32, swizzle_b=swz_32,
                                output_dtype=torch.bfloat16,
                            ),
                        )
                    )
                if tw_rec is not None and swz_32 is not None:
                    no_swz = getattr(swizzle_enum, "NO_SWIZZLE", None)
                    nvfp4_candidates.append(
                        (
                            "NVFP4_dual_BlockWise1x16_TensorWise_swz32",
                            lambda: F.scaled_mm(
                                a_fp4, b_fp4.t(),
                                scale_a=[sa_b16, sa_glob], scale_recipe_a=[b1x16, tw_rec],
                                scale_b=[sb_b16, sb_glob], scale_recipe_b=[b1x16, tw_rec],
                                swizzle_a=[swz_32, no_swz], swizzle_b=[swz_32, no_swz],
                                output_dtype=torch.bfloat16,
                            ),
                        )
                    )
                for label, fn in nvfp4_candidates:
                    try:
                        _ = fn()
                        torch.cuda.synchronize()
                        st = bench_interleaved({label: fn}, flops, warmup=5, rounds=12, vram_state=vram_state)[label]
                        st["speedup_vs_bf16"] = round(bf16_ms / st["median_ms"], 3)
                        out["f_scaled_mm_tests"].append({"mode": label, "supported": True, "stats": st})
                    except Exception as e:
                        out["f_scaled_mm_tests"].append({"mode": label, "supported": False, "error": f"{type(e).__name__}: {e}"})
                del a_fp4, b_fp4, sa_b16, sb_b16, sa_glob, sb_glob
            except Exception as e:
                out["f_scaled_mm_tests"].append({"mode": "NVFP4_setup", "supported": False, "error": f"{type(e).__name__}: {e}"})

        del a_fp8, b_fp8, sa_r, sb_r

    # Also test torch._scaled_mm_v2 directly with basic signature inspection
    if hasattr(torch, "_scaled_mm_v2"):
        try:
            a_fp8, sa_r = triton_rowwise_fp8_quant(a_bf16)
            b_fp8, sb_r = triton_rowwise_fp8_quant(b_bf16)
            _ = torch._scaled_mm_v2(
                a_fp8, b_fp8.t(), [sa_r], [1], [sb_r.t()], [1], out_dtype=torch.bfloat16
            )
            torch.cuda.synchronize()
            out["scaled_mm_v2_tests"].append({"mode": "basic_recipe_1", "supported": True})
            del a_fp8, b_fp8, sa_r, sb_r
        except Exception as e:
            out["scaled_mm_v2_tests"].append({"mode": "basic_recipe_1", "supported": False, "error": f"{type(e).__name__}: {e}"})

    del a_bf16, b_bf16
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 8. Numerical & Gradient Parity + 5-Step Toy 2-Layer AdamW Test
# ---------------------------------------------------------------------------
def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = bf.norm().clamp(min=1e-12)
    return float((af - bf).norm() / denom)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def run_parity_checks(vram_state: Dict[str, float]) -> Dict[str, Any]:
    torch.manual_seed(123)
    M, K, N = 2048, 2048, 2048
    x0 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    g0 = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)

    # Check Triton quantizer parity vs eager rowwise/colwise reference
    xq_tr, sx_tr = triton_rowwise_fp8_quant(x0)
    sx_ref = (x0.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)) / FP8_MAX
    xq_ref = (x0.float() / sx_ref).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    row_quant_scale_rel = _rel_err(sx_tr, sx_ref)
    row_quant_val_rel = _rel_err(xq_tr.float() * sx_tr, xq_ref.float() * sx_ref)

    xtq_tr, sxt_tr = triton_colwise_fp8_quant_t(x0)
    sxt_ref = (x0.abs().amax(dim=0, keepdim=False).float().clamp(min=1e-12) / FP8_MAX).unsqueeze(-1)
    xtq_ref = (x0.t().float() / sxt_ref).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    col_quant_scale_rel = _rel_err(sxt_tr, sxt_ref)
    col_quant_val_rel = _rel_err(xtq_tr.float() * sxt_tr, xtq_ref.float() * sxt_ref)

    # Reference BF16 FWD+BWD
    x_bf = x0.clone().requires_grad_(True)
    w_bf = w0.clone().requires_grad_(True)
    y_bf = F.linear(x_bf, w_bf, None)
    y_bf.backward(g0)

    linear_parity: Dict[str, Any] = {}
    for fa in (False, True):
        x_fp = x0.clone().requires_grad_(True)
        w_fp = w0.clone().requires_grad_(True)
        y_fp = TritonFP8LinearFn.apply(x_fp, w_fp, None, fa)
        y_fp.backward(g0)
        linear_parity[f"fast_accum_{fa}"] = {
            "fwd_rel_err": round(_rel_err(y_fp, y_bf), 6),
            "fwd_cos": round(_cos_sim(y_fp, y_bf), 6),
            "fwd_max_abs_err": round(float((y_fp.float() - y_bf.float()).abs().max().item()), 6),
            "grad_x_rel_err": round(_rel_err(x_fp.grad, x_bf.grad), 6),
            "grad_x_cos": round(_cos_sim(x_fp.grad, x_bf.grad), 6),
            "grad_w_rel_err": round(_rel_err(w_fp.grad, w_bf.grad), 6),
            "grad_w_cos": round(_cos_sim(w_fp.grad, w_bf.grad), 6),
        }

    # 5-step toy 2-layer BF16 vs Triton-FP8 training loss parity with AdamW
    class Toy2Layer(nn.Module):
        def __init__(self, d: int, use_fp8: bool, fast_accum: bool = False):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(d, d, dtype=torch.bfloat16) * (1.0 / math.sqrt(d)))
            self.w2 = nn.Parameter(torch.randn(d, d, dtype=torch.bfloat16) * (1.0 / math.sqrt(d)))
            self.use_fp8 = use_fp8
            self.fast_accum = fast_accum

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_fp8:
                h = TritonFP8LinearFn.apply(x, self.w1, None, self.fast_accum)
                h = F.silu(h)
                return TritonFP8LinearFn.apply(h, self.w2, None, self.fast_accum)
            h = F.linear(x, self.w1, None)
            h = F.silu(h)
            return F.linear(h, self.w2, None)

    d_toy = 1024
    torch.manual_seed(777)
    m_bf16 = Toy2Layer(d_toy, use_fp8=False).cuda()
    m_fp8 = Toy2Layer(d_toy, use_fp8=True, fast_accum=False).cuda()
    m_fp8.load_state_dict(m_bf16.state_dict())

    opt_bf16 = torch.optim.AdamW(m_bf16.parameters(), lr=1e-3)
    opt_fp8 = torch.optim.AdamW(m_fp8.parameters(), lr=1e-3)

    bf16_losses: List[float] = []
    fp8_losses: List[float] = []
    for step in range(5):
        torch.manual_seed(1000 + step)
        bx = torch.randn((256, d_toy), device="cuda", dtype=torch.bfloat16)
        by = torch.randn((256, d_toy), device="cuda", dtype=torch.bfloat16)

        opt_bf16.zero_grad(set_to_none=True)
        l_bf = F.mse_loss(m_bf16(bx), by)
        l_bf.backward()
        opt_bf16.step()
        bf16_losses.append(round(float(l_bf.item()), 6))

        opt_fp8.zero_grad(set_to_none=True)
        l_fp = F.mse_loss(m_fp8(bx), by)
        l_fp.backward()
        opt_fp8.step()
        fp8_losses.append(round(float(l_fp.item()), 6))

    _track_peak(vram_state)

    final_loss_rel_diff = abs(fp8_losses[-1] - bf16_losses[-1]) / max(bf16_losses[-1], 1e-12)
    del x0, w0, g0, x_bf, w_bf, y_bf, m_bf16, m_fp8, opt_bf16, opt_fp8
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "quantizer_parity": {
            "rowwise_scale_rel_err": round(row_quant_scale_rel, 7),
            "rowwise_dequant_rel_err": round(row_quant_val_rel, 7),
            "colwise_t_scale_rel_err": round(col_quant_scale_rel, 7),
            "colwise_t_dequant_rel_err": round(col_quant_val_rel, 7),
        },
        "linear_parity_2048": linear_parity,
        "toy_2layer_adamw_5steps": {
            "bf16_losses": bf16_losses,
            "triton_fp8_losses": fp8_losses,
            "final_loss_abs_diff": round(abs(fp8_losses[-1] - bf16_losses[-1]), 6),
            "final_loss_rel_diff": round(final_loss_rel_diff, 6),
        },
    }


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.reset_peak_memory_stats()
    vram_state = {"max_peak_gib": 0.0}

    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"[canary] Device: {dev_name} sm_{cc[0]}{cc[1]} | torch {torch.__version__} | triton {triton.__version__}")

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": {
            "device_name": dev_name,
            "compute_capability": f"sm_{cc[0]}{cc[1]}",
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
        },
        "parity": {},
        "linear_benchmarks": {},
        "grouped_mm_probe": {},
        "nvfp4_mxfp8_probe": {},
    }

    print("[canary] Running numerical & gradient parity + 5-step AdamW test...")
    report["parity"] = run_parity_checks(vram_state)
    p_fa_f = report["parity"]["linear_parity_2048"]["fast_accum_False"]
    p_fa_t = report["parity"]["linear_parity_2048"]["fast_accum_True"]
    print(
        f"  fa=False: fwd_rel={p_fa_f['fwd_rel_err']} gx_cos={p_fa_f['grad_x_cos']} gw_cos={p_fa_f['grad_w_cos']}"
    )
    print(
        f"  fa=True : fwd_rel={p_fa_t['fwd_rel_err']} gx_cos={p_fa_t['grad_x_cos']} gw_cos={p_fa_t['grad_w_cos']}"
    )

    for (M, K, N) in [(16384, 2048, 2048), (16384, 2048, 1024)]:
        key = f"{M}x{K}x{N}"
        print(f"[canary] Benchmarking interleaved A/B linear shape ({M}, {K}) @ ({K}, {N})...")
        res = run_linear_shape_benchmarks(M, K, N, vram_state)
        report["linear_benchmarks"][key] = res
        comp_str = (
            f" compile={res['fwd']['compile_rowwise_fp8']['median_ms']:.3f}ms ({res['fwd']['compile_rowwise_fp8']['speedup_vs_bf16']:.2f}x)"
            if "compile_rowwise_fp8" in res["fwd"]
            else ""
        )
        print(
            f"  FWD : bf16={res['fwd']['bf16_linear']['median_ms']:.3f}ms "
            f"legacy={res['fwd']['legacy_fp8_eager']['median_ms']:.3f}ms"
            f"{comp_str} "
            f"raw_smm={res['fwd']['raw_scaled_mm_rowwise_fa_true']['median_ms']:.3f}ms ({res['fwd']['raw_scaled_mm_rowwise_fa_true']['speedup_vs_bf16']:.2f}x) "
            f"triton(fa=F)={res['fwd']['triton_fp8_fa_false']['median_ms']:.3f}ms ({res['fwd']['triton_fp8_fa_false']['speedup_vs_bf16']:.2f}x) "
            f"triton(fa=T)={res['fwd']['triton_fp8_fa_true']['median_ms']:.3f}ms ({res['fwd']['triton_fp8_fa_true']['speedup_vs_bf16']:.2f}x)"
        )
        qb = res["quant_breakdown_ms"]
        print(
            f"  QNT : row_x={qb['triton_rowwise_quant_x']['median_ms']:.3f}ms "
            f"row_w={qb['triton_rowwise_quant_w']['median_ms']:.3f}ms "
            f"colt_w={qb['triton_colwise_quant_t_w']['median_ms']:.3f}ms "
            f"colt_x={qb['triton_colwise_quant_t_x']['median_ms']:.3f}ms"
        )
        print(
            f"  F+B : bf16={res['fwdbwd']['bf16_linear']['median_ms']:.3f}ms "
            f"legacy={res['fwdbwd']['legacy_fp8_eager']['median_ms']:.3f}ms "
            f"triton(fa=F)={res['fwdbwd']['triton_fp8_fa_false']['median_ms']:.3f}ms ({res['fwdbwd']['triton_fp8_fa_false']['speedup_vs_bf16']:.2f}x) "
            f"triton(fa=T)={res['fwdbwd']['triton_fp8_fa_true']['median_ms']:.3f}ms ({res['fwdbwd']['triton_fp8_fa_true']['speedup_vs_bf16']:.2f}x)"
        )

    print("[canary] Probing torch._scaled_grouped_mm vs F.grouped_mm (28x2048x1024, M_total=8192)...")
    report["grouped_mm_probe"] = probe_grouped_mm(vram_state)

    print("[canary] Probing Blackwell sm_121 NVFP4 / MXFP8...")
    report["nvfp4_mxfp8_probe"] = probe_blackwell_nvfp4_mxfp8(vram_state)

    # Recommendation gate:
    # true iff FWD+BWD speedup >= 1.15x AND FWD rel_err < 0.05 AND grad_cos > 0.995
    b_main = report["linear_benchmarks"]["16384x2048x2048"]["fwdbwd"]
    best_fb_sp = max(
        b_main["triton_fp8_fa_false"]["speedup_vs_bf16"],
        b_main["triton_fp8_fa_true"]["speedup_vs_bf16"],
    )
    use_fa_best = (
        b_main["triton_fp8_fa_true"]["speedup_vs_bf16"]
        >= b_main["triton_fp8_fa_false"]["speedup_vs_bf16"]
    )
    p_sel = p_fa_t if use_fa_best else p_fa_f
    min_grad_cos = min(p_sel["grad_x_cos"], p_sel["grad_w_cos"])
    recommend = (
        (best_fb_sp >= 1.15)
        and (p_sel["fwd_rel_err"] < 0.05)
        and (min_grad_cos > 0.995)
    )

    report["decision"] = {
        "best_fwdbwd_speedup_16384x2048x2048": best_fb_sp,
        "best_fast_accum": use_fa_best,
        "fwd_rel_err": p_sel["fwd_rel_err"],
        "min_grad_cos": min_grad_cos,
        "criteria": {
            "fwdbwd_speedup_gte_1_15x": best_fb_sp >= 1.15,
            "fwd_rel_err_lt_0_05": p_sel["fwd_rel_err"] < 0.05,
            "grad_cos_gt_0_995": min_grad_cos > 0.995,
        },
        "recommend_enable_fp8": recommend,
    }
    report["recommend_enable_fp8"] = recommend
    report["max_peak_gib"] = round(vram_state["max_peak_gib"], 4)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[canary] DONE. recommend_enable_fp8={recommend} | "
        f"best_fwdbwd_speedup={best_fb_sp:.3f}x | max_peak_gib={report['max_peak_gib']:.3f} GiB"
    )
    print(f"[canary] Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
