#!/usr/bin/env python3
"""Full-stack quantitative calculation suite (Levels 0-6) for Aurelius-Zero-4B-A1B."""
from __future__ import annotations

import json
import math
from pathlib import Path


def main() -> None:
    d = 2048
    n_layers = 20
    n_gdn = 15
    n_attn = 5
    n_heads = 16
    n_kv = 4
    hd = d // n_heads
    h_exp = 1024
    n_exp_s1 = 23
    n_exp_s2 = 28
    vocab = 32768
    seq_len = 2048

    # Level 0: Creation / Tokenizer / Data
    # Stage-1 power law fit from autopsy_ckpt_024000.json: L(D_B) = 1.740 + 0.5167 * D_B^(-0.4415)
    l_2b = 1.740 + 0.5167 * (2.0 ** -0.4415)
    l_10b = 1.740 + 0.5167 * (10.0 ** -0.4415)

    # Level 1: Hybrid Memory & Attention
    gdn_state_bytes_bf16 = n_gdn * n_heads * hd * hd * 2
    attn_kv_bytes_per_tok_bf16 = n_attn * 2 * n_kv * hd * 2
    engram_slots = 262144
    engram_dim = 128
    engram_params = engram_slots * engram_dim
    engram_bytes_bf16 = engram_params * 2
    dp_gdn_params_per_layer = d * 32 + 32 * (n_heads * (hd // 2))
    zs_sgda_params_per_layer = n_heads + (d * n_heads + n_heads)

    # Level 2: MoE Capacity & SS-ASTE Dead-Param Recovery
    routed_params_per_exp = 3 * d * h_exp
    total_routed_s2 = n_layers * n_exp_s2 * routed_params_per_exp
    dead_frac_ckpt24k = 0.901
    recovered_routed_params = int(total_routed_s2 * dead_frac_ckpt24k)
    comb_28_k1 = math.comb(28, 1)
    comb_64_k4 = math.comb(64, 4)

    # Level 3: Looped Depth & xHC
    xhc_act_bytes_per_layer_mbs8 = 8 * seq_len * 4 * d * 2  # [B=8, T=2048, 4, 2048] bf16
    taps_speedup_vs_k2 = 2.0 / 1.68
    taps_speedup_vs_k3 = 3.0 / 1.91

    # Level 4: Optimizer & Blackwell Numerics
    gb10_peak_tflops_bf16 = 100.0
    gb10_observed_tflops = 20.25
    gb10_mfu = gb10_observed_tflops / gb10_peak_tflops_bf16
    rht_sqnr_db_before = 19.66
    rht_sqnr_db_after = 20.46
    swa3_gain_nats = 1.1322 - 1.0778  # from kaggle_gdn_horizon_r3_20261215.json

    # Level 5: Post-Training & Self-Play
    opd_r16_gain_p1 = 1.3156 - 1.1804
    opd_r1_gain_p1 = 1.3156 - 1.1967
    opd_r1_capture_frac = opd_r1_gain_p1 / opd_r16_gain_p1

    # Level 6: Inference
    readout_bytes_per_layer = 28 * 4  # 28 experts * 4 bytes

    calcs = {
        "level0_creation_data": {
            "vocab_size": vocab,
            "stage1_power_law_2B_proj": round(l_2b, 4),
            "stage1_power_law_10B_proj": round(l_10b, 4),
        },
        "level1_hybrid_memory": {
            "gdn_recurrent_state_mb_bf16": round(gdn_state_bytes_bf16 / (1024 ** 2), 2),
            "attn_kv_kb_per_token_bf16": round(attn_kv_bytes_per_tok_bf16 / 1024, 2),
            "engram_params": engram_params,
            "engram_mb_bf16": round(engram_bytes_bf16 / (1024 ** 2), 2),
            "dp_gdn_params_per_layer": dp_gdn_params_per_layer,
            "zs_sgda_params_per_layer": zs_sgda_params_per_layer,
        },
        "level2_moe_capacity": {
            "total_routed_params_s2": total_routed_s2,
            "dead_routed_frac_ckpt24k": dead_frac_ckpt24k,
            "recovered_routed_params_via_ss_aste": recovered_routed_params,
            "combinations_28_k1": comb_28_k1,
            "combinations_64_k4": comb_64_k4,
        },
        "level3_looped_depth": {
            "xhc_stream_mb_per_layer_mbs8": round(xhc_act_bytes_per_layer_mbs8 / (1024 ** 2), 2),
            "taps_speedup_vs_k2": round(taps_speedup_vs_k2, 3),
            "taps_speedup_vs_k3": round(taps_speedup_vs_k3, 3),
        },
        "level4_numerics_optim": {
            "gb10_observed_mfu": round(gb10_mfu, 4),
            "selective_rht_sqnr_db_gain": round(rht_sqnr_db_after - rht_sqnr_db_before, 2),
            "cooldown_swa3_gain_nats": round(swa3_gain_nats, 4),
        },
        "level5_post_training": {
            "anchored_opd_r16_p1_gain": round(opd_r16_gain_p1, 4),
            "anchored_opd_r1_p1_gain": round(opd_r1_gain_p1, 4),
            "anchored_opd_r1_capture_frac": round(opd_r1_capture_frac, 4),
        },
        "level6_inference": {
            "conditional_28_readout_bytes_per_layer": readout_bytes_per_layer,
        },
    }
    out_text = json.dumps(calcs, indent=2)
    for dst in (
        Path("/home/aurelien033/Aurelius/docs/reports/creation_to_completion_calcs_20261215.json"),
        Path("/home/aurelien033/aurelius_initiative/arch_synthesis/creation_to_completion_calcs_20261215.json"),
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(out_text + "\n")
    print(out_text)


if __name__ == "__main__":
    main()
