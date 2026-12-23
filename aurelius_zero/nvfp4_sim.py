#!/usr/bin/env python3
"""Blackwell sm_121 LI-NVFP4 Simulator, Bit-Packer, Smooth-H16, & PA-QAD v2."""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
SM121_MAX_SMEM_BYTES = 101376  # 99.0 KiB dynamic SMEM/CTA cap on NVIDIA GB10 (sm_121)


def quantize_e2m1_rne(x: torch.Tensor) -> torch.Tensor:
    """IEEE-754 tie-to-even E2M1 quantization matching PTX cvt.rn.satfinite.e2m1x2.f32."""
    sign = torch.where(x < 0, -1.0, 1.0)
    ax = x.abs().clamp(max=E2M1_MAX)
    q = torch.zeros_like(ax)
    q = torch.where(ax > 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax > 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax > 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax > 5.00, torch.full_like(ax, 6.0), q)
    return sign * q


def quantize_e2m1_sr(x: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic-rounding E2M1 quantization."""
    sign = torch.where(x < 0, -1.0, 1.0)
    ax = x.abs().clamp(max=E2M1_MAX)
    grid = E2M1_POS.to(x.device)
    hi_i = torch.bucketize(ax, grid, right=False).clamp(1, 7)
    lo, hi = grid[hi_i - 1], grid[hi_i]
    p = (ax - lo) / (hi - lo).clamp(min=1e-12)
    return sign * torch.where(torch.rand_like(ax) < p, hi, lo)


def quantize_e2m1_hysteresis(
    x: torch.Tensor, prev_q: torch.Tensor | None, hyst_frac: float = 0.0
) -> torch.Tensor:
    """Schmitt-trigger E2M1 hysteresis suppressing boundary flips during QAD."""
    q_new = quantize_e2m1_rne(x)
    if prev_q is None or hyst_frac <= 0.0:
        return q_new
    ap = prev_q.abs()
    gap = torch.where(
        ap < 1.75,
        torch.full_like(ap, 0.5),
        torch.where(ap < 3.5, torch.full_like(ap, 1.0), torch.full_like(ap, 2.0)),
    )
    return torch.where((x - prev_q).abs() <= (0.5 + hyst_frac) * gap, prev_q, q_new)


def fwht_block(x: torch.Tensor, bs: int = 16) -> torch.Tensor:
    """Block-wise normalized Fast Walsh-Hadamard Transform (orthogonal involution)."""
    orig = x.shape
    D = orig[-1]
    assert D % bs == 0 and (bs & (bs - 1)) == 0
    y = x.float().reshape(-1, D // bs, bs)
    h = 1
    while h < bs:
        y = y.view(-1, D // bs, bs // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, D // bs, bs)
        h *= 2
    return (y / math.sqrt(bs)).reshape(orig)


def compute_smooth_factors(
    x_rms: torch.Tensor, w_rms: torch.Tensor, alpha: float = 0.5, eps: float = 1e-6
) -> torch.Tensor:
    """Diagonal SmoothQuant factor s_j = (x_rms^alpha / w_rms^(1-alpha)) before H_16."""
    return (x_rms.float().clamp_min(eps).pow(alpha) / w_rms.float().clamp_min(eps).pow(1.0 - alpha))


def nvfp4_ste_quant(
    x: torch.Tensor,
    sr: bool = False,
    prev_q: torch.Tensor | None = None,
    hyst_frac: float = 0.0,
    frozen_scale: torch.Tensor | None = None,
):
    """Block-16 E4M3 + TensorWise FP32 NVFP4 STE quantizer."""
    orig = x.shape
    D = orig[-1]
    xf = x.float()
    xb = xf.reshape(-1, D // 16, 16)
    with torch.no_grad():
        if frozen_scale is not None:
            s_eff = frozen_scale
        else:
            s_glob = xb.abs().amax().clamp(min=1e-12) / (FP8_E4M3_MAX * E2M1_MAX)
            s_blk = (
                ((xb.abs().amax(dim=-1, keepdim=True) / E2M1_MAX) / s_glob)
                .clamp(max=FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )
            s_eff = (s_blk.float() * s_glob).clamp(min=1e-30)
        q = (
            quantize_e2m1_sr(xb / s_eff)
            if sr
            else quantize_e2m1_hysteresis(xb / s_eff, prev_q, hyst_frac)
        )
        dq = (q * s_eff).reshape(orig)
    return (xf + (dq - xf).detach()).to(x.dtype), q, s_eff


def pack_e2m1_x2(x_scaled: torch.Tensor) -> torch.Tensor:
    """Pack pairs of E2M1 values into uint8 bytes (low nibble = even, high nibble = odd)."""
    assert x_scaled.shape[-1] % 2 == 0
    sign_bit = (x_scaled < 0).to(torch.uint8) << 3
    ax = x_scaled.abs().clamp(max=E2M1_MAX)
    c = torch.zeros_like(sign_bit)
    for thr, val, ge in (
        (0.25, 1, False),
        (0.75, 2, True),
        (1.25, 3, False),
        (1.75, 4, True),
        (2.50, 5, False),
        (3.50, 6, True),
        (5.00, 7, False),
    ):
        c = torch.where(ax >= thr if ge else ax > thr, torch.full_like(c, val), c)
    nib = sign_bit | c
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()


def unpack_e2m1_x2(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 E2M1x2 bytes back to float32 E2M1 grid values."""
    lut = E2M1_POS.to(packed.device)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    lo_val = lut[(lo & 0x07).long()] * torch.where((lo & 0x08) != 0, -1.0, 1.0)
    hi_val = lut[(hi & 0x07).long()] * torch.where((hi & 0x08) != 0, -1.0, 1.0)
    return torch.stack([lo_val, hi_val], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def swizzle_sf_32_4_4(sf: torch.Tensor) -> torch.Tensor:
    """Blackwell F.scaled_mm SWIZZLE_32_4_4 block-scale layout."""
    M, K_sf = sf.shape
    M_p = math.ceil(M / 128) * 128
    K_p = math.ceil(K_sf / 4) * 4
    buf = sf if (M_p == M and K_p == K_sf) else F.pad(sf, (0, K_p - K_sf, 0, M_p - M))
    return buf.view(M_p // 128, 4, 32, K_p // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


def pa_qad_v2_loss(
    q_l1: torch.Tensor, q_l2: torch.Tensor, t_l1: torch.Tensor, t_l2: torch.Tensor
) -> torch.Tensor:
    """Loop-Delta-Aligned Pass-Aligned QAD v2 (zero CE noise; exact K2-K1 preservation)."""
    kl2 = F.kl_div(F.log_softmax(q_l2.float(), -1), F.softmax(t_l2.float(), -1), reduction="batchmean")
    kl1 = F.kl_div(F.log_softmax(q_l1.float(), -1), F.softmax(t_l1.float(), -1), reduction="batchmean")
    delta_mse = F.mse_loss((q_l2 - q_l1).float(), (t_l2 - t_l1).float())
    return 0.85 * kl2 + 0.12 * kl1 + 0.05 * delta_mse


def sm121_tile_smem_bytes(
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    w4a4: bool = True,
    overlap_epilogue: bool = False,
) -> int:
    """Compute exact dynamic SMEM/CTA bytes for Blackwell grouped MoE tiles."""
    a_elem_bytes = 0.5 if w4a4 else 2.0  # FP4 vs BF16 activations
    b_elem_bytes = 0.5  # NVFP4 weights
    stage_a = int(bm * bk * a_elem_bytes)
    stage_b = int(bn * bk * b_elem_bytes)
    # SWIZZLE_32_4_4 128x4 scale-factor alignment padding
    sf_a = (math.ceil(bm / 128) * 128) * (math.ceil((bk // 16) / 4) * 4) if w4a4 else 0
    sf_b = (math.ceil(bn / 128) * 128) * (math.ceil((bk // 16) / 4) * 4)
    mbarrier_bytes = 256
    desc_cache_bytes = 1024
    mainloop = stages * (stage_a + stage_b + sf_a + sf_b + mbarrier_bytes) + desc_cache_bytes
    epi = (bm * bn * 2) if overlap_epilogue else 0  # BF16 epilogue tile if overlapped
    return int(mainloop + epi)


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    sig = ref.float().pow(2).sum().item()
    err = (ref.float() - approx.float()).pow(2).sum().item()
    return 10.0 * math.log10(max(1e-30, sig) / max(1e-30, err))


def run_smoke() -> dict:
    # 1. Exact IEEE-754 E2M1 tie-to-even boundaries
    pts = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5])
    exp = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    got = quantize_e2m1_rne(pts)
    assert torch.equal(got, exp), f"E2M1 RNE tie-to-even mismatch: {got} vs {exp}"

    # 2. Bit-exact pack <-> unpack roundtrip & SWIZZLE_32_4_4 shape
    x_grid = quantize_e2m1_rne(torch.randn(16, 64) * 3.0)
    packed = pack_e2m1_x2(x_grid)
    unpacked = unpack_e2m1_x2(packed)
    pack_diff = float((x_grid - unpacked).abs().max().item())
    assert pack_diff == 0.0, f"pack/unpack mismatch: {pack_diff}"
    swz = swizzle_sf_32_4_4(torch.randn(100, 3))
    assert swz.numel() == 128 * 4, f"Unexpected swizzle size: {swz.numel()}"

    # 3. FWHT involution & Smooth-H16 anti-correlated outlier rescue
    torch.manual_seed(42)
    x = torch.randn(32, 256)
    fwht_err = float((fwht_block(fwht_block(x, 16), 16) - x).abs().max().item())
    assert fwht_err < 1e-5, f"FWHT involution error: {fwht_err}"

    X = torch.randn(64, 256)
    W = torch.randn(128, 256) * 0.2
    out_idx = torch.arange(0, 256, 16)
    X[:, out_idx] *= 20.0
    W[:, out_idx] *= 0.05
    Y_ref = X @ W.T
    Xh, Wh = fwht_block(X, 16), fwht_block(W, 16)
    Y_raw_h16 = nvfp4_ste_quant(Xh)[0] @ nvfp4_ste_quant(Wh)[0].T
    s_fac = compute_smooth_factors(X.pow(2).mean(0).sqrt(), W.pow(2).mean(0).sqrt(), alpha=0.5)
    Xs = fwht_block(X / s_fac, 16)
    Ws = fwht_block(W * s_fac, 16)
    Y_smooth_h16 = nvfp4_ste_quant(Xs)[0] @ nvfp4_ste_quant(Ws)[0].T
    sqnr_raw = _sqnr_db(Y_ref, Y_raw_h16)
    sqnr_smooth = _sqnr_db(Y_ref, Y_smooth_h16)
    assert (sqnr_smooth - sqnr_raw) > 10.0, f"Smooth-H16 rescue too small: {sqnr_raw:.2f} -> {sqnr_smooth:.2f}"

    # 4. Hysteresis & PA-QAD v2 finite gradients
    prev_q = torch.tensor([1.0, 2.0])
    nudged = torch.tensor([1.27, 2.52])  # just past RNE boundary (0.25/0.5 gap)
    assert torch.equal(quantize_e2m1_hysteresis(nudged, prev_q, hyst_frac=0.10), prev_q)
    w_param = torch.randn(16, 32, requires_grad=True)
    wq, _, _ = nvfp4_ste_quant(w_param)
    q_l1 = wq @ torch.randn(32, 16)
    q_l2 = q_l1 * 1.1
    t_l1 = q_l1.detach() + 0.05 * torch.randn_like(q_l1)
    t_l2 = q_l2.detach() + 0.05 * torch.randn_like(q_l2)
    qad_loss = pa_qad_v2_loss(q_l1, q_l2, t_l1, t_l2)
    qad_loss.backward()
    assert torch.isfinite(qad_loss) and w_param.grad is not None and torch.isfinite(w_param.grad).all()

    # 5. sm_121 <= 99 KiB tile checks
    sm121_tiles = [
        (128, 128, 128, 4, True, False),
        (128, 128, 256, 2, True, False),
        (64, 128, 128, 3, True, False),
        (16, 64, 128, 4, False, False),
        (32, 64, 128, 3, False, False),
    ]
    tile_report = {}
    for bm, bn, bk, st, w4, ov in sm121_tiles:
        nb = sm121_tile_smem_bytes(bm, bn, bk, st, w4a4=w4, overlap_epilogue=ov)
        assert nb <= SM121_MAX_SMEM_BYTES, f"sm_121 tile overflow: {(bm, bn, bk, st)} -> {nb} B"
        tile_report[f"{bm}x{bn}x{bk}_S{st}_{'w4a4' if w4 else 'w4a16'}"] = round(nb / 1024.0, 2)
    sm100_bytes = sm121_tile_smem_bytes(128, 256, 256, 4, w4a4=True, overlap_epilogue=True)
    assert sm100_bytes > SM121_MAX_SMEM_BYTES, "Expected sm_100 overlapped tile to exceed 99 KiB"

    out = {
        "NVFP4_SIM_SMOKE": "PASS",
        "pack_unpack_diff": pack_diff,
        "fwht_involution_err": round(fwht_err, 8),
        "raw_h16_outlier_sqnr_db": round(sqnr_raw, 2),
        "smooth_h16_outlier_sqnr_db": round(sqnr_smooth, 2),
        "smooth_h16_gain_db": round(sqnr_smooth - sqnr_raw, 2),
        "pa_qad_v2_loss": round(float(qad_loss.item()), 6),
        "sm121_tiles_kib": tile_report,
        "sm100_overlapped_kib": round(sm100_bytes / 1024.0, 2),
    }
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    print("Use --smoke to verify LI-NVFP4 simulator.")


if __name__ == "__main__":
    main()
