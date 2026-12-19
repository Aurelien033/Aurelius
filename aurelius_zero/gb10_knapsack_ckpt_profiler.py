#!/usr/bin/env python3
"""
GB10 Knapsack Checkpointing Profiler for AureliusZero Stage-2 Lean Blocks.

Profiles exact Stage-2 AureliusZeroBlock(is_attn=False) [GDN] and
AureliusZeroBlock(is_attn=True) [GQA] across 3 sequence lengths:
  - seq_len=2048, probe_mbs=2  -> target Legs 1-4: mbs=16, k=1, 20 blocks (frac=0.70)
  - seq_len=4096, probe_mbs=1  -> target Legs 5-6: mbs=8,  k=2, 32 blocks (frac=0.80)
  - seq_len=8192, probe_mbs=1  -> target Legs 7-8: mbs=4,  k=2, 32 blocks (frac=0.80)

Uses interleaved A/B timing trials (GDN-nockpt, GDN-ckpt, GQA-nockpt, GQA-ckpt)
to cancel co-resident GPU scheduling jitter while keeping peak CUDA VRAM < 2.0 GiB.
Solves the exact 0/1 Knapsack DP at the same VRAM budget as Bresenham checkpointing.
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

REPO_DIR = "/home/aurelien033/aurelius_zero"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from train_4b_a1b import AureliusZeroBlock, ModelConfig  # noqa: E402

REPORT_PATH = Path("/home/aurelien033/Aurelius/docs/reports/gb10_knapsack_ckpt_profile_20261218.json")
VRAM_LIMIT_GIB = 2.0
BYTES_PER_MIB = 1024.0 * 1024.0
BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0


def build_stage2_cfg(seq_len: int) -> ModelConfig:
    return ModelConfig(
        d=2048,
        n_heads=16,
        n_kv=4,
        n_experts=28,
        parent_experts=23,
        top_k=1,
        h_exp=1024,
        seq_len=seq_len,
        shared_expert=True,
        use_xhc=True,
        grouped_moe=True,
        attn_head_gate=True,
        shared_token_gate=True,
        attn_diff_gate=True,
        gdn_conv=True,
        gdn2_decoupled=True,
    )


def _clear_cuda() -> None:
    torch.cuda.empty_cache()


def run_single_variant(
    blk: AureliusZeroBlock,
    probe_mbs: int,
    seq_len: int,
    d: int,
    use_ckpt: bool,
) -> dict[str, float]:
    blk.zero_grad(set_to_none=True)
    x = torch.randn(probe_mbs, seq_len, 4, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem_before_fwd = int(torch.cuda.memory_allocated())

    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)

    e0.record()
    if use_ckpt:
        y, aux = checkpoint(blk, x, 0, None, None, None, None, None, None, use_reentrant=False)
    else:
        y, aux = blk(x, pass_idx=0)
    e1.record()
    torch.cuda.synchronize()
    mem_after_fwd = int(torch.cuda.memory_allocated())

    loss = (y * dy).sum() + aux
    loss.backward()
    e2.record()

    torch.cuda.synchronize()

    fwd_ms = float(e0.elapsed_time(e1))
    bwd_ms = float(e1.elapsed_time(e2))
    peak_bytes = int(torch.cuda.max_memory_allocated())
    peak_mb = peak_bytes / BYTES_PER_MIB
    retained_mb = (mem_after_fwd - mem_before_fwd) / BYTES_PER_MIB

    # Release all activation / gradient buffers immediately
    del loss, aux, y, dy, x
    blk.zero_grad(set_to_none=True)

    return {
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
        "total_ms": fwd_ms + bwd_ms,
        "peak_mb": peak_mb,
        "peak_gib": peak_bytes / BYTES_PER_GIB,
        "retained_mb": retained_mb,
    }


def check_parity(
    blk: AureliusZeroBlock,
    probe_mbs: int,
    seq_len: int,
    d: int,
) -> dict[str, float]:
    torch.manual_seed(1234)
    x_ref = torch.randn(probe_mbs, seq_len, 4, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x_ref)

    blk.zero_grad(set_to_none=True)
    y_ref, aux_ref = blk(x_ref, pass_idx=0)
    loss_ref = (y_ref * dy).sum() + aux_ref
    loss_ref.backward()
    g_ref = x_ref.grad.detach().clone()
    y_ref_d = y_ref.detach().clone()
    del loss_ref, aux_ref, y_ref
    blk.zero_grad(set_to_none=True)

    x_ckpt = x_ref.detach().clone().requires_grad_(True)
    y_ckpt, aux_ckpt = checkpoint(blk, x_ckpt, 0, None, None, None, None, None, None, use_reentrant=False)
    loss_ckpt = (y_ckpt * dy).sum() + aux_ckpt
    loss_ckpt.backward()
    g_ckpt = x_ckpt.grad.detach().clone()
    y_ckpt_d = y_ckpt.detach().clone()
    del loss_ckpt, aux_ckpt, y_ckpt
    blk.zero_grad(set_to_none=True)

    y_max_diff = float((y_ref_d - y_ckpt_d).abs().max().item())
    g_max_diff = float((g_ref - g_ckpt).abs().max().item())
    del x_ref, x_ckpt, dy, g_ref, g_ckpt, y_ref_d, y_ckpt_d
    return {"y_max_abs_diff": y_max_diff, "x_grad_max_abs_diff": g_max_diff}


def solve_knapsack_exact(
    n_blocks: int,
    ckpt_frac: float,
    gdn_rec_ms: float,
    gdn_mem_mb: float,
    gqa_rec_ms: float,
    gqa_mem_mb: float,
    gdn_step_ms: float,
    gqa_step_ms: float,
) -> dict:
    """
    Compare naive Bresenham checkpointing vs exact 0/1 Knapsack DP at the same VRAM budget.
    Block pattern matches AureliusZeroLM: is_attn = ((s + 1) % 4 == 0).
    """
    is_attn = [((s + 1) % 4 == 0) for s in range(n_blocks)]
    n_gqa = sum(is_attn)
    n_gdn = n_blocks - n_gqa

    naive_ckpt_mask = [
        (int((s + 1) * ckpt_frac) > int(s * ckpt_frac)) for s in range(n_blocks)
    ]
    naive_unckpt_gdn = sum(1 for s in range(n_blocks) if (not naive_ckpt_mask[s]) and (not is_attn[s]))
    naive_unckpt_gqa = sum(1 for s in range(n_blocks) if (not naive_ckpt_mask[s]) and is_attn[s])

    budget_mb = naive_unckpt_gdn * gdn_mem_mb + naive_unckpt_gqa * gqa_mem_mb
    naive_saved_ms = naive_unckpt_gdn * gdn_rec_ms + naive_unckpt_gqa * gqa_rec_ms
    naive_recomp_paid_ms = (n_gdn - naive_unckpt_gdn) * gdn_rec_ms + (n_gqa - naive_unckpt_gqa) * gqa_rec_ms
    base_step_ms = n_gdn * gdn_step_ms + n_gqa * gqa_step_ms
    naive_total_step_ms = base_step_ms + naive_recomp_paid_ms

    # Exact 0/1 Knapsack over the 2 block types (zero rounding error)
    best_saved_ms = -1.0
    best_used_mb = 0.0
    best_u_gdn = 0
    best_u_gqa = 0

    for u_gdn in range(n_gdn + 1):
        for u_gqa in range(n_gqa + 1):
            used_mb = u_gdn * gdn_mem_mb + u_gqa * gqa_mem_mb
            if used_mb <= budget_mb + 1e-6:
                saved_ms = u_gdn * gdn_rec_ms + u_gqa * gqa_rec_ms
                if (saved_ms > best_saved_ms + 1e-9) or (
                    abs(saved_ms - best_saved_ms) <= 1e-9 and used_mb < best_used_mb
                ):
                    best_saved_ms = saved_ms
                    best_used_mb = used_mb
                    best_u_gdn = u_gdn
                    best_u_gqa = u_gqa

    # Cross-check with standard 1D integer 0/1 Knapsack DP (0.1 MiB resolution)
    scale = 10
    cap = int(round(budget_mb * scale))
    dp = [0.0] * (cap + 1)
    for s in range(n_blocks):
        w = max(1, int(round((gqa_mem_mb if is_attn[s] else gdn_mem_mb) * scale)))
        v = gqa_rec_ms if is_attn[s] else gdn_rec_ms
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    dp_1d_check_ms = dp[cap]

    # Build deterministic boolean checkpoint mask (True = checkpointed, False = uncheckpointed)
    # Spread uncheckpointed blocks evenly within each type.
    def _spread_unckpt_indices(total: int, count: int) -> set[int]:
        if count <= 0:
            return set()
        if count >= total:
            return set(range(total))
        return {int(i * total / count) for i in range(count)}

    gdn_positions = [s for s in range(n_blocks) if not is_attn[s]]
    gqa_positions = [s for s in range(n_blocks) if is_attn[s]]
    unckpt_gdn_local = _spread_unckpt_indices(n_gdn, best_u_gdn)
    unckpt_gqa_local = _spread_unckpt_indices(n_gqa, best_u_gqa)

    knapsack_ckpt_mask = [True] * n_blocks
    for local_idx, global_s in enumerate(gdn_positions):
        if local_idx in unckpt_gdn_local:
            knapsack_ckpt_mask[global_s] = False
    for local_idx, global_s in enumerate(gqa_positions):
        if local_idx in unckpt_gqa_local:
            knapsack_ckpt_mask[global_s] = False

    gain_ms = best_saved_ms - naive_saved_ms
    dp_recomp_paid_ms = (n_gdn - best_u_gdn) * gdn_rec_ms + (n_gqa - best_u_gqa) * gqa_rec_ms
    dp_total_step_ms = base_step_ms + dp_recomp_paid_ms
    projected_step_pct_gain = (100.0 * gain_ms / naive_total_step_ms) if naive_total_step_ms > 0 else 0.0

    naive_ms_per_mb = (naive_saved_ms / budget_mb) if budget_mb > 0 else 0.0
    dp_ms_per_mb = (best_saved_ms / best_used_mb) if best_used_mb > 0 else 0.0
    gain_ms_per_mb = dp_ms_per_mb - naive_ms_per_mb

    return {
        "n_blocks": n_blocks,
        "n_gdn": n_gdn,
        "n_gqa": n_gqa,
        "naive_act_ckpt_frac": ckpt_frac,
        "naive_n_unckpt_gdn": naive_unckpt_gdn,
        "naive_n_unckpt_gqa": naive_unckpt_gqa,
        "naive_budget_mb": round(budget_mb, 3),
        "naive_saved_ms": round(naive_saved_ms, 3),
        "naive_recomp_paid_ms": round(naive_recomp_paid_ms, 3),
        "naive_total_step_ms": round(naive_total_step_ms, 3),
        "naive_saved_ms_per_mb": round(naive_ms_per_mb, 6),
        "naive_ckpt_mask": naive_ckpt_mask,
        "n_unckpt_gdn": best_u_gdn,
        "n_unckpt_gqa": best_u_gqa,
        "knapsack_used_mb": round(best_used_mb, 3),
        "knapsack_saved_ms": round(best_saved_ms, 3),
        "knapsack_recomp_paid_ms": round(dp_recomp_paid_ms, 3),
        "knapsack_total_step_ms": round(dp_total_step_ms, 3),
        "saved_ms_per_mb": round(dp_ms_per_mb, 6),
        "gain_ms_per_mb": round(gain_ms_per_mb, 6),
        "gain_ms": round(gain_ms, 3),
        "projected_step_pct_gain": round(projected_step_pct_gain, 4),
        "dp_1d_crosscheck_saved_ms": round(dp_1d_check_ms, 3),
        "ckpt_mask": knapsack_ckpt_mask,
        "ckpt_mask_str": "".join("1" if c else "0" for c in knapsack_ckpt_mask),
    }


def profile_config(
    name: str,
    seq_len: int,
    probe_mbs: int,
    target_mbs: int,
    k_passes: int,
    n_blocks: int,
    naive_ckpt_frac: float,
    n_warmup: int = 2,
    n_trials: int = 6,
) -> dict:
    cfg = build_stage2_cfg(seq_len)
    scale = target_mbs / float(probe_mbs)

    # Keep only the active block on GPU during each interleaved variant
    # to guarantee peak allocated VRAM stays strictly < 2.0 GiB even at seq_len=8192.
    torch.manual_seed(42)
    blk_gdn = AureliusZeroBlock(cfg, is_attn=False).to(dtype=torch.bfloat16)
    blk_gqa = AureliusZeroBlock(cfg, is_attn=True).to(dtype=torch.bfloat16)
    blk_gdn.train()
    blk_gqa.train()

    parity = {}
    for label, blk in (("gdn", blk_gdn), ("gqa", blk_gqa)):
        blk.to("cuda")
        parity[label] = check_parity(blk, probe_mbs, seq_len, cfg.d)
        blk.to("cpu")
        _clear_cuda()

    # Warmup each variant
    for _ in range(n_warmup):
        for blk, use_ckpt in ((blk_gdn, False), (blk_gdn, True), (blk_gqa, False), (blk_gqa, True)):
            blk.to("cuda")
            run_single_variant(blk, probe_mbs, seq_len, cfg.d, use_ckpt)
            blk.to("cpu")
            _clear_cuda()

    samples: dict[str, list[dict[str, float]]] = {
        "gdn_nockpt": [],
        "gdn_ckpt": [],
        "gqa_nockpt": [],
        "gqa_ckpt": [],
    }
    max_peak_gib = 0.0

    # Interleaved A/B timing trials
    for t in range(n_trials):
        order = (
            ("gdn_nockpt", blk_gdn, False),
            ("gdn_ckpt", blk_gdn, True),
            ("gqa_nockpt", blk_gqa, False),
            ("gqa_ckpt", blk_gqa, True),
        )
        # Rotate slightly on odd trials for extra symmetry
        if t % 2 == 1:
            order = (order[2], order[3], order[0], order[1])
        for key, blk, use_ckpt in order:
            blk.to("cuda")
            res = run_single_variant(blk, probe_mbs, seq_len, cfg.d, use_ckpt)
            blk.to("cpu")
            _clear_cuda()
            samples[key].append(res)
            if res["peak_gib"] > max_peak_gib:
                max_peak_gib = res["peak_gib"]

    del blk_gdn, blk_gqa
    _clear_cuda()

    def _summarize(label: str) -> dict[str, float]:
        nc = samples[f"{label}_nockpt"]
        ck = samples[f"{label}_ckpt"]
        fwd_ms = statistics.median([x["fwd_ms"] for x in nc])
        fwd_ckpt_ms = statistics.median([x["fwd_ms"] for x in ck])
        bwd_nockpt_ms = statistics.median([x["bwd_ms"] for x in nc])
        bwd_ckpt_ms = statistics.median([x["bwd_ms"] for x in ck])
        recompute_ms = bwd_ckpt_ms - bwd_nockpt_ms
        peak_nockpt_mb = statistics.median([x["peak_mb"] for x in nc])
        peak_ckpt_mb = statistics.median([x["peak_mb"] for x in ck])
        retained_nockpt_mb = statistics.median([x["retained_mb"] for x in nc])
        retained_ckpt_mb = statistics.median([x["retained_mb"] for x in ck])
        saved_mem_mb = retained_nockpt_mb - retained_ckpt_mb
        ms_per_gib = (recompute_ms / (saved_mem_mb / 1024.0)) if saved_mem_mb > 0 else 0.0
        return {
            "fwd_ms": round(fwd_ms, 4),
            "fwd_ckpt_ms": round(fwd_ckpt_ms, 4),
            "bwd_nockpt_ms": round(bwd_nockpt_ms, 4),
            "bwd_ckpt_ms": round(bwd_ckpt_ms, 4),
            "total_nockpt_ms": round(fwd_ms + bwd_nockpt_ms, 4),
            "total_ckpt_ms": round(fwd_ckpt_ms + bwd_ckpt_ms, 4),
            "recompute_ms": round(recompute_ms, 4),
            "peak_nockpt_mb": round(peak_nockpt_mb, 3),
            "peak_ckpt_mb": round(peak_ckpt_mb, 3),
            "retained_nockpt_mb": round(retained_nockpt_mb, 3),
            "retained_ckpt_mb": round(retained_ckpt_mb, 3),
            "saved_mem_mb": round(saved_mem_mb, 3),
            "ms_per_gib": round(ms_per_gib, 4),
            "scaled_recompute_ms": round(recompute_ms * scale, 4),
            "scaled_saved_mem_mb": round(saved_mem_mb * scale, 3),
            "scaled_total_nockpt_ms": round((fwd_ms + bwd_nockpt_ms) * scale, 4),
            "raw_bwd_nockpt_ms": [round(x["bwd_ms"], 4) for x in nc],
            "raw_bwd_ckpt_ms": [round(x["bwd_ms"], 4) for x in ck],
            "raw_peak_nockpt_mb": [round(x["peak_mb"], 3) for x in nc],
            "raw_peak_ckpt_mb": [round(x["peak_mb"], 3) for x in ck],
            "raw_retained_nockpt_mb": [round(x["retained_mb"], 3) for x in nc],
            "raw_retained_ckpt_mb": [round(x["retained_mb"], 3) for x in ck],
        }

    gdn = _summarize("gdn")
    gqa = _summarize("gqa")

    knapsack = solve_knapsack_exact(
        n_blocks=n_blocks,
        ckpt_frac=naive_ckpt_frac,
        gdn_rec_ms=gdn["scaled_recompute_ms"],
        gdn_mem_mb=gdn["scaled_saved_mem_mb"],
        gqa_rec_ms=gqa["scaled_recompute_ms"],
        gqa_mem_mb=gqa["scaled_saved_mem_mb"],
        gdn_step_ms=gdn["scaled_total_nockpt_ms"],
        gqa_step_ms=gqa["scaled_total_nockpt_ms"],
    )

    return {
        "name": name,
        "seq_len": seq_len,
        "probe_mbs": probe_mbs,
        "target_mbs": target_mbs,
        "scale_factor": scale,
        "k_passes": k_passes,
        "n_blocks": n_blocks,
        "n_warmup": n_warmup,
        "n_trials": n_trials,
        "max_peak_gib": round(max_peak_gib, 4),
        "parity": parity,
        "gdn": gdn,
        "gqa": gqa,
        "knapsack": knapsack,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required"
    device_name = torch.cuda.get_device_name(0)
    t_start = time.time()

    specs = [
        {
            "name": "legs_1_4_seq2048",
            "seq_len": 2048,
            "probe_mbs": 2,
            "target_mbs": 16,
            "k_passes": 1,
            "n_blocks": 20,
            "naive_ckpt_frac": 0.70,
        },
        {
            "name": "legs_5_6_seq4096",
            "seq_len": 4096,
            "probe_mbs": 1,
            "target_mbs": 8,
            "k_passes": 2,
            "n_blocks": 32,
            "naive_ckpt_frac": 0.80,
        },
        {
            "name": "legs_7_8_seq8192",
            "seq_len": 8192,
            "probe_mbs": 1,
            "target_mbs": 4,
            "k_passes": 2,
            "n_blocks": 32,
            "naive_ckpt_frac": 0.80,
        },
    ]

    results = []
    global_max_peak_gib = 0.0
    for spec in specs:
        print(f"[profiler] Running {spec['name']} (seq={spec['seq_len']}, probe_mbs={spec['probe_mbs']}, target_mbs={spec['target_mbs']})...", flush=True)
        res = profile_config(**spec, n_warmup=1, n_trials=4)
        results.append(res)
        global_max_peak_gib = max(global_max_peak_gib, res["max_peak_gib"])
        gdn, gqa, ks = res["gdn"], res["gqa"], res["knapsack"]
        print(
            f"  max_peak={res['max_peak_gib']:.4f} GiB | "
            f"GDN: rec={gdn['recompute_ms']:.3f}ms mem={gdn['saved_mem_mb']:.1f}MB ({gdn['ms_per_gib']:.2f} ms/GiB) | "
            f"GQA: rec={gqa['recompute_ms']:.3f}ms mem={gqa['saved_mem_mb']:.1f}MB ({gqa['ms_per_gib']:.2f} ms/GiB)",
            flush=True,
        )
        print(
            f"  Knapsack: naive(u_gdn={ks['naive_n_unckpt_gdn']}, u_gqa={ks['naive_n_unckpt_gqa']}) -> "
            f"dp(u_gdn={ks['n_unckpt_gdn']}, u_gqa={ks['n_unckpt_gqa']}) | "
            f"saved_ms/MB={ks['saved_ms_per_mb']:.6f} (gain={ks['gain_ms_per_mb']:+.6f}) | "
            f"gain={ks['gain_ms']:+.3f}ms ({ks['projected_step_pct_gain']:+.3f}% step)",
            flush=True,
        )
        if res["max_peak_gib"] >= VRAM_LIMIT_GIB:
            print(f"  [WARNING] peak VRAM {res['max_peak_gib']:.4f} GiB exceeded limit {VRAM_LIMIT_GIB:.2f} GiB!", flush=True)

    elapsed_s = time.time() - t_start
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device_name,
        "torch_version": torch.__version__,
        "elapsed_s": round(elapsed_s, 2),
        "vram_limit_gib": VRAM_LIMIT_GIB,
        "max_peak_gib": round(global_max_peak_gib, 4),
        "within_vram_limit": bool(global_max_peak_gib < VRAM_LIMIT_GIB),
        "profiles": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[profiler] Done in {elapsed_s:.1f}s | max_peak_gib={global_max_peak_gib:.4f} | report={REPORT_PATH}")


if __name__ == "__main__":
    main()
