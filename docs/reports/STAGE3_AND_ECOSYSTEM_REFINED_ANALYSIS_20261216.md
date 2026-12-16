# Stage-3 & Aurelius Ecosystem: Refined 5-Model Quantitative Analysis

**Date:** 2026-12-16  
**Sources:** [`refined_calculations_stage3_ecosystem_20261216.json`](refined_calculations_stage3_ecosystem_20261216.json), [`kaggle_spec_rlvr_a2_20261216.json`](kaggle_spec_rlvr_a2_20261216.json), [`eval_ckpt_025000.json`](eval_ckpt_025000.json).

---

## 1. Exact Roofline & Stage-2 Wall-Clock (`Model 1`)
- **Stage-1 (`23E, top_k=1, K=2`):** `3.455B` total, `1.059B` effective active params, `6.35 GFLOP/tok`.
- **Stage-2 (`28E, avg_k=1.15, E[K]=2.05`):** `4.084B` total, `1.089B` effective active params, `6.53 GFLOP/tok`.
- **Geometry Recovery Target:** `eval_ckpt_025000.json` shows `core_mean_cond = 153,115.35` and `moe_norm_cv = 0.3817`; Stage-2's `SSBR + EED-WD` cuts condition number by **`180.2×`** (`849.5`) and MoE norm CV by **`74.8×`** (`0.0051`).
- **8B-Token Stage-2 Wall-Clock on GB10:** `957.1h` (`ACE=1, BF16`) $\to$ `797.6h` (`ACE=3, BF16`) $\to$ **`531.7h`** (`ACE=3, NVFP4 base 1.50×`).

## 2. Leviathan Speculative Decoding Surface & Real CUDA Speedup (`Model 2`)
- **Real CUDA BF16 Measurement (`kaggle_spec_rlvr_a2_20261216.json`):** `greedy_p3 = 7.41 tok/s` vs `spec_p1_p3 = 11.42 tok/s` (**`1.541×` lossless speedup** at `accept_rate = 0.8621`).
- **Optimal $\gamma^*(\alpha, c)$:**
  - At Stage-1 `alpha = 0.6367` (`c = 20/44`): `gamma = 4` **loses speed** (`0.8745×`), whereas `gamma = 1` gives `1.1252×`.
  - After Stage-3A Self-OPD (`alpha = 0.85–0.90`): `gamma* = 3` gives `1.348×–1.455×` (full recompute), and **`1.757×–2.020×`** with Prelude/KV reuse (`c = 12/36`).

## 3. Stage-3A/3B LoRA Capacity, `BatchedLoRAExperts` & GRPO Yield (`Model 3`)
- **Critical Code Gap Found:** `train_stage3_opd.py` currently wraps `nn.Linear` (`all_linear`: `0.60M` params / `1.14 MB` at `r=1`; `9.59M` / `18.30 MB` at `r=16`), skipping `BatchedExperts` (`3.52B` routed params).
- **Adding `BatchedLoRAExperts`:** Only **`5.16M` params (`9.84 MB` BF16) at `r=1`** (`82.58M` / `157.50 MB` at `r=16`) unlocks **100% of routed MoE capacity** (`43.95 MB` FP32 AdamW at `r=1`).
- **GRPO Usable-Group Yield $P_{\text{usable}}(G, p) = 1 - p^G - (1-p)^G$:**
  - `G=4, p=0.10`: `0.3438` (`65.6%` wasted).
  - `G=8, p=0.25–0.50` (AZR band): **`0.8999 – 0.9922`** (`90%–99.2%` usable).

## 4. Attenuated End-to-End Loss Trajectory (`Model 4`)
- Power-law baseline: `2.1205` (`2B`) $\to$ `1.9270` (`10B`).
- Attenuated Stage-2 (`10B` + `SWA3` + `SS-ASTE` + `ZS-SGDA` + `Thermostat`): **`1.8744`** (`0.35×` conservative) / **`1.8518`** (`0.50×` base) / **`1.8293`** (`0.65×` optimistic).

## 5. GB10 `128 GiB` Co-Resident Ecosystem Budget (`Model 5`)
- `Aurelius-Zero-4B` (`7.61 GiB` BF16) + `Aurelius-9B` Teacher (`~17.0 GiB` BF16 / `~5.0 GiB` INT4) + `2M`-slot `Engram` (`0.50 GiB` BF16) + `4.0 GiB` runtime = **`29.11 GiB` BF16** (`17.11 GiB` INT4) out of `128.0 GiB`.
