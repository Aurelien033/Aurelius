#!/usr/bin/env python3
"""Refined 5-Model Mathematical Calculation Engine for Stage-2, Stage-3, Speculative Serving & GB10 Ecosystem."""
from __future__ import annotations

import json
import math
from pathlib import Path


def leviathan_speedup(alpha: float, gamma: int, c: float) -> float:
    if alpha >= 1.0:
        return (gamma + 1) / (c * gamma + 1.0)
    num = 1.0 - (alpha ** (gamma + 1))
    den = (1.0 - alpha) * (c * gamma + 1.0)
    return num / max(1e-12, den)


def main() -> None:
    d, h_exp = 2048, 1024
    n_layers, n_gdn, n_attn = 20, 15, 5
    n_heads, n_kv = 16, 4
    hd = d // n_heads
    vocab = 32768

    # Model 1: Exact Parameter, Active-Param, FLOP/tok & Stage-2 Wall-Clock Roofline
    # Per-layer non-MoE params:
    # GDN: q,k,v,z (4*d^2) + o (d^2) + a,b (2*d*nh) + norm (~2*d)
    # Attn: q (d^2) + k,v (2*d*nkv*hd) + o (d^2)
    # Shared expert: 3 * d * h_exp; Routed expert: 3 * d * h_exp
    emb_params = vocab * d
    gdn_params_per_layer = 5 * d * d + 2 * d * n_heads
    attn_params_per_layer = 2 * d * d + 2 * d * (n_kv * hd)
    exp_params = 3 * d * h_exp  # 6,291,456 per expert
    s1_total_params = emb_params + n_gdn * gdn_params_per_layer + n_attn * attn_params_per_layer + n_layers * (1 + 23) * exp_params
    s2_total_params = emb_params + n_gdn * gdn_params_per_layer + n_attn * attn_params_per_layer + n_layers * (1 + 28) * exp_params

    # Active params per forward pass (K=2 passes over 12 core layers => 4 + 2*12 + 4 = 32 layer-evals)
    # Stage-1: top_k=1 => 1 shared + 1 routed = 2 experts/layer; Stage-2: avg_k=1.15 => 2.15 experts/layer
    s1_active_per_layer_mix = (n_gdn * gdn_params_per_layer + n_attn * attn_params_per_layer) / n_layers
    s1_active_eff = emb_params + 32 * (s1_active_per_layer_mix + 2.0 * exp_params)
    s2_active_eff = emb_params + int(4 + 2.05 * 12 + 4) * (s1_active_per_layer_mix + 2.15 * exp_params)
    s1_flops_per_tok = 6 * s1_active_eff
    s2_flops_per_tok = 6 * s2_active_eff

    # Stage-2 8B-token wall-clock hours on GB10 (baseline 2,388 tok/s at ACE=1, K=2)
    base_tps = 2388.0 * (s1_active_eff / s2_active_eff)
    stage2_hours = {}
    for ace, ace_mult in [(1, 1.00), (2, 1.143), (3, 1.20), (4, 1.231)]:
        for nvfp4_label, nv_mult in [("bf16", 1.00), ("nvfp4_cons", 1.36), ("nvfp4_base", 1.50), ("nvfp4_opt", 1.61)]:
            eff_tps = base_tps * ace_mult * nv_mult
            hrs = (8e9 / eff_tps) / 3600.0
            stage2_hours[f"ace{ace}_{nvfp4_label}"] = {"eff_tps": round(eff_tps, 1), "hours_8B": round(hrs, 1)}

    model1 = {
        "s1_total_params_B": round(s1_total_params / 1e9, 3),
        "s2_total_params_B": round(s2_total_params / 1e9, 3),
        "s1_effective_active_params_B": round(s1_active_eff / 1e9, 3),
        "s2_effective_active_params_B": round(s2_active_eff / 1e9, 3),
        "s1_flops_per_tok_G": round(s1_flops_per_tok / 1e9, 2),
        "s2_flops_per_tok_G": round(s2_flops_per_tok / 1e9, 2),
        "geometry_recovery": {
            "ckpt25k_cond": 153115.35,
            "ssbr_cond_range": [268.8, 849.5],
            "cond_reduction_x": round(153115.35 / 849.5, 1),
            "ckpt25k_moe_cv": 0.3817,
            "eed_wd_moe_cv": 0.0051,
            "moe_cv_reduction_x": round(0.3817 / 0.0051, 1),
        },
        "stage2_8B_hours": stage2_hours,
    }

    # Model 2: Exact Leviathan Speculative Decoding S(alpha, gamma, c) & Optimal gamma*
    alphas = [0.6367, 0.75, 0.85, 0.8621, 0.90, 0.95]
    c_ratios = {"p1_p3_full_20_44": 20.0 / 44.0, "p1_p2_20_32": 20.0 / 32.0, "core_only_12_36": 12.0 / 36.0}
    spec_surface = {}
    for c_name, c_val in c_ratios.items():
        spec_surface[c_name] = {}
        for a in alphas:
            best_g, best_s = 1, 0.0
            by_g = {}
            for g in range(1, 9):
                s = leviathan_speedup(a, g, c_val)
                by_g[str(g)] = round(s, 4)
                if s > best_s:
                    best_s, best_g = s, g
            spec_surface[c_name][str(a)] = {"opt_gamma": best_g, "opt_speedup": round(best_s, 4), "gamma_4_speedup": by_g["4"]}

    model2 = {
        "cuda_measured_spec_p1_p3": {"greedy_tok_s": 7.41, "spec_tok_s": 11.42, "speedup": round(11.42 / 7.41, 3), "accept_rate": 0.8621},
        "leviathan_surface": spec_surface,
    }

    # Model 3: Stage-3A/3B LoRA Capacity, BatchedLoRAExperts & GRPO P_usable(G, p)
    # all_linear per block: GDN (q,k,v,z,o: 5 * d*d) or Attn (q,o: 2*d*d + k,v: 2*d*nkv*hd) + shared (3*d*h_exp) + router (d*28)
    all_linear_shapes = []
    for bi in range(n_layers):
        if bi in (3, 7, 11, 15, 19):
            all_linear_shapes.extend([(d, d), (d, n_kv * hd), (d, n_kv * hd), (d, d)])
        else:
            all_linear_shapes.extend([(d, d)] * 5)
        all_linear_shapes.extend([(d, h_exp), (d, h_exp), (h_exp, d), (d, 28)])
    batched_expert_shapes = [(d, h_exp), (d, h_exp), (h_exp, d)] * (n_layers * 28)

    lora_table = {}
    for r in (1, 4, 8, 16, 32):
        p_lin = sum(r * (m_in + m_out) for m_in, m_out in all_linear_shapes)
        p_exp = sum(r * (m_in + m_out) for m_in, m_out in batched_expert_shapes)
        p_tot = p_lin + p_exp
        lora_table[f"r{r}"] = {
            "all_linear_params_M": round(p_lin / 1e6, 2),
            "all_linear_bf16_MB": round(p_lin * 2 / (1024 ** 2), 2),
            "batched_experts_params_M": round(p_exp / 1e6, 2),
            "batched_experts_bf16_MB": round(p_exp * 2 / (1024 ** 2), 2),
            "combined_params_M": round(p_tot / 1e6, 2),
            "combined_bf16_MB": round(p_tot * 2 / (1024 ** 2), 2),
            "combined_adamw_fp32_MB": round(p_tot * 8 / (1024 ** 2), 2),
        }

    grpo_yield = {}
    for G in (2, 4, 8, 16):
        grpo_yield[f"G{G}"] = {f"p{p}": round(1.0 - (p ** G) - ((1.0 - p) ** G), 4) for p in (0.05, 0.10, 0.25, 0.50)}

    model3 = {"lora_capacity_4b": lora_table, "grpo_usable_yield": grpo_yield}

    # Model 4: Attenuated End-to-End Loss Trajectory (2B -> 10B -> Stage-3)
    l_2b = 1.740 + 0.5167 * (2.0 ** -0.4415)
    l_10b = 1.740 + 0.5167 * (10.0 ** -0.4415)
    # Pilot deltas: SWA3 (-0.0544), SS-ASTE (-0.0181 on p2), ZS-SGDA+Thermostat (-0.0778 on p2), Anchored-OPD p1 (-0.1352)
    raw_s2_gain = 0.0544 + 0.0181 + 0.0778
    model4 = {
        "power_law_2B": round(l_2b, 4),
        "power_law_10B_baseline": round(l_10b, 4),
        "stage2_conservative_035x": round(l_10b - 0.35 * raw_s2_gain, 4),
        "stage2_base_050x": round(l_10b - 0.50 * raw_s2_gain, 4),
        "stage2_optimistic_065x": round(l_10b - 0.65 * raw_s2_gain, 4),
    }

    # Model 5: Exact GB10 128 GiB Unified-Memory Co-Resident Budget
    zero_bf16_gib = (s2_total_params * 2) / (1024 ** 3)
    teacher_9b_int4_gib = 5.0
    teacher_9b_bf16_gib = 17.0
    engram_2m_bf16_gib = (2_097_152 * 128 * 2) / (1024 ** 3)
    model5 = {
        "gb10_total_unified_gib": 128.0,
        "zero_4b_bf16_gib": round(zero_bf16_gib, 2),
        "engram_2m_slots_bf16_gib": round(engram_2m_bf16_gib, 2),
        "coresident_opd_int4_teacher_gib": round(zero_bf16_gib + teacher_9b_int4_gib + engram_2m_bf16_gib + 4.0, 2),
        "coresident_opd_bf16_teacher_gib": round(zero_bf16_gib + teacher_9b_bf16_gib + engram_2m_bf16_gib + 4.0, 2),
    }

    out = {"model1_roofline": model1, "model2_speculative": model2, "model3_stage3_rlvr": model3, "model4_loss_trajectory": model4, "model5_gb10_memory": model5}
    out_text = json.dumps(out, indent=2)
    for dst in (
        Path("/home/aurelien033/Aurelius/docs/reports/refined_calculations_stage3_ecosystem_20261216.json"),
        Path("/home/aurelien033/aurelius_initiative/arch_synthesis/refined_calculations_stage3_ecosystem_20261216.json"),
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(out_text + "\n")
    print(out_text)


if __name__ == "__main__":
    main()
