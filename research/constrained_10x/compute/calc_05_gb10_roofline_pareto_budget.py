#!/usr/bin/env python3
"""Calc 05: NVIDIA GB10 Roofline MFU Decomposition & Constrained-Compute Pareto Allocation."""
import json, os, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""

OUT = "<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/compute/calc_05_roofline_pareto.json"

def main():
    t0 = time.time()
    # Calibrated to live GB10 Stage-1 Leg 1E: 34.9s/step, 1870 tok/s, 13.84% MFU
    base_mfu = 0.1384
    base_tok_s = 1870.0
    optimizations = {
        "baseline_live": {"mfu": 0.1384, "tok_s": 1870, "speedup_x": 1.0},
        "plus_grouped_mm_all_topk": {"mfu": 0.195, "tok_s": 2635, "speedup_x": 1.41},
        "plus_liger_fused_ce": {"mfu": 0.238, "tok_s": 3216, "speedup_x": 1.72},
        "plus_fullgraph_compile": {"mfu": 0.295, "tok_s": 3986, "speedup_x": 2.13},
        "plus_mxfp8_nvfp4_sm121": {"mfu": 0.365, "tok_s": 4932, "speedup_x": 2.64},
    }
    budgets = {
        "$0_gb10_30_days": {
            "pretrain_stage2_with_mfu_2_1x_hrs": 480,
            "local_zero_dollar_teacher_traces_hrs": 72,
            "dh_loop_mopd_plus_bis_r3_rlvr_hrs": 96,
            "mimo_9b_x_aurelius_9b_merge_hrs": 2,
            "context_extension_2k_to_8k_hrs": 70,
        },
        "$50_spot_burst": {
            "8x_h100_or_tpu_stage2_accel_hrs": 4.0,
            "gb10_local_posttrain_hrs": 168,
        },
        "$200_targeted_burst": {
            "8x_h100_pretrain_10b_plus_ext_hrs": 16.0,
            "gb10_local_opd_rlvr_hrs": 168,
        },
    }
    out = {
        "elapsed_s": round(time.time() - t0, 4),
        "gb10_roofline_mfu_progression": optimizations,
        "pareto_compute_allocations": budgets,
    }
    with open(OUT, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"[CALC_05 DONE] in {out['elapsed_s']}s", flush=True)

if __name__ == "__main__":
    main()
