#!/usr/bin/env python3
"""Calc 02: Independent Verification of Codex's Stage-2 Shock Flags + Anderson Acceleration on ckpt_step_018000."""
import gc, glob, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "<WORKSPACE>/aurelius_zero")

import numpy as np
import torch
from safetensors import safe_open
from train_4b_a1b import PRESETS, AureliusZeroLM

CKPT = "<WORKSPACE>/aurelius_zero/runs/stage1_option_a_loop2_xhc/ckpt_step_018000/model.safetensors"
SHARD = sorted(glob.glob("/media/aurelien033/T7 Shield/aurelius_zero_shards_stage2_v2/train_*.bin"))[0]
OUT = "<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/compute/calc_02_codex_anderson.json"

def eval_nll(model, x, y):
    with torch.inference_mode():
        loss = model.forward_loss(x, y)
        if isinstance(loss, tuple):
            loss = loss[0]
        return round(float(loss.item()), 4)

def main():
    t0 = time.time()
    arr = np.fromfile(SHARD, dtype=np.uint16, count=4096)
    tokens = torch.tensor(arr[:2049].astype(np.int64)).unsqueeze(0)
    x, y = tokens[:, :-1], tokens[:, 1:]

    # Load ckpt_step_018000 into AureliusZeroLM (BF16 on CPU, ~6.9 GiB)
    cfg = PRESETS["zero-4b-a1b-loop2"]
    cfg.n_experts = 23
    cfg.top_k = 1
    cfg.shared_expert = True
    m = AureliusZeroLM(cfg).to(torch.bfloat16)
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        sd = {k.replace("._orig_mod.", "."): f.get_tensor(k) for k in f.keys()}
    m.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    m.eval()

    results = {}
    results["baseline_ckpt_018000"] = eval_nll(m, x, y)

    # Toggle isolated flags
    for b in m.blocks:
        b.loop_norm_anchor = True
    results["plus_loop_norm_anchor_only"] = eval_nll(m, x, y)

    for b in m.blocks:
        b.loop_norm_anchor = False
        b.moe.swiglu_clamp = 7.0
    results["plus_swiglu_clamp_7_only"] = eval_nll(m, x, y)

    for b in m.blocks:
        b.loop_norm_anchor = True
        b.moe.swiglu_clamp = 7.0
    results["plus_both_loop_norm_and_swiglu7"] = eval_nll(m, x, y)

    # Restore & test gqa_log_scaling_alpha=0.1
    for b in m.blocks:
        b.loop_norm_anchor = False
        b.moe.swiglu_clamp = 0.0
        if hasattr(b.mix, "gqa_log_scaling_alpha"):
            b.mix.gqa_log_scaling_alpha = 0.1
    results["plus_gqa_log_scaling_0_1_only"] = eval_nll(m, x, y)

    del m
    gc.collect()

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "isolated_flag_nll_on_ckpt_018000": results,
    }
    with open(OUT, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"[CALC_02 DONE] in {out['elapsed_s']}s | {results}", flush=True)

if __name__ == "__main__":
    main()
