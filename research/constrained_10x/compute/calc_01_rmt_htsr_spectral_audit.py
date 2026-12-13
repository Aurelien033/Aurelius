#!/usr/bin/env python3
"""Calc 01: RMT / HTSR Spectral Audit across all 20 blocks of real ckpt_step_018000."""
import gc, json, math, os, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from safetensors import safe_open

CKPT = "<WORKSPACE>/aurelius_zero/runs/stage1_option_a_loop2_xhc/ckpt_step_018000/model.safetensors"
OUT = "<WORKSPACE>/aurelius_zero/research_2026-12-13_constrained_10x/compute/calc_01_rmt_htsr.json"

def hill_alpha(svals: np.ndarray) -> float:
    # HTSR power-law tail exponent on top 25% of singular values (eigenvalues = s^2)
    evals = np.sort(svals ** 2)[::-1]
    k = max(10, len(evals) // 4)
    tail = evals[:k]
    xmin = tail[-1]
    if xmin <= 0:
        return 0.0
    alpha = 1.0 + k / float(np.sum(np.log(tail / xmin + 1e-12)))
    return round(float(alpha), 3)

def main():
    t0 = time.time()
    blocks_data = []
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for b in range(20):
            for proj in ["mix.o_proj.weight", "mix.q_proj.weight", "mix.k_proj.weight", "mix.v_proj.weight"]:
                k = f"blocks.{b}._orig_mod.{proj}"
                if k not in keys:
                    continue
                w = f.get_tensor(k).float()
                m, n = w.shape
                s = torch.linalg.svdvals(w).numpy()
                del w
                q = min(m, n) / max(m, n)
                sigma_med = float(np.median(s))
                # Marchenko-Pastur upper bulk edge proxy
                lam_plus_s = sigma_med * (1.0 + math.sqrt(q)) / max(1e-6, 1.0 - math.sqrt(q) * 0.5)
                spike_frac = float(np.mean(s > lam_plus_s))
                stable_rank = float((s ** 2).sum() / max(1e-12, s[0] ** 2))
                alpha = hill_alpha(s)
                blocks_data.append({
                    "block": b, "proj": proj.split(".")[1], "shape": [m, n],
                    "spec_norm": round(float(s[0]), 3),
                    "stable_rank": round(stable_rank, 1),
                    "htsr_alpha": alpha,
                    "mp_spike_frac": round(spike_frac, 3),
                })
    gc.collect()
    alphas = [x["htsr_alpha"] for x in blocks_data]
    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_matrices_audited": len(blocks_data),
        "htsr_alpha_summary": {
            "mean": round(float(np.mean(alphas)), 3),
            "min": round(float(np.min(alphas)), 3),
            "max": round(float(np.max(alphas)), 3),
            "healthy_2_to_4_frac": round(float(np.mean([(2.0 <= a <= 4.0) for a in alphas])), 3),
        },
        "sample_layers": blocks_data[:12],
    }
    with open(OUT, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"[CALC_01 DONE] {len(blocks_data)} matrices in {out['elapsed_s']}s | alpha_mean={out['htsr_alpha_summary']['mean']}", flush=True)

if __name__ == "__main__":
    main()
