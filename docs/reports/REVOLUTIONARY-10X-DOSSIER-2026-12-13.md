# Aurelius Revolutionary 10× Master Dossier (2026-12-13)

> **Scope:** 12-scout frontier lab/GitHub/HF/arXiv sweep + 5 CPU-only real-checkpoint & scaling calculations + 4-agent synthesis & adversarial red-team for **`Aurelius-Zero-4B-A1B`** and **`Aurelius-9B`**.

## 1. Real-Checkpoint & Quantitative Findings (Dec 13)

- **Stage-1 Live Scaling (`calc_01`):** Step `17,976` (`1.178B` tokens; now past step `18,000` / `1.180B` tokens), best `val_loss=2.2136` at step `17,900`, Chinchilla fit `R²=0.96597`.
- **Muon Sub-Gaussian Weights vs. Hadamard MXFP4 (`calc_02`):** On real `ckpt_step_017500` MoE weights (`blocks.0._orig_mod.moe.experts.w1[0]`), Muon training keeps raw kurtosis at `2.438` (sub-Gaussian). Applying Walsh-Hadamard rotation *increases* kurtosis to `3.035` and **drops** MXFP4 SQNR from **`19.606 dB` → `18.905 dB`** (`-0.701 dB` regression). **Decision:** Keep native/GPTQ-lite MXFP4 on Muon-trained weights.
- **Mechanistic Forward Eval (`calc_03`):** On `ckpt_step_017500` (`2,048` held-out tokens from `val_0000.bin`):
  - Loop-depth NLL: `K=1: 4.8723` → **`K=2: 4.3845`** → `K=3: 4.5099` → `K=4: 4.7242` (confirms `K=2` optimal and `K=3,4` drift without `--loop-norm-anchor`).
  - Contrastive decoding (`K=2` vs `K=1`): `alpha=0.0` (`4.3845` NLL, `26.51%` top-1) beat non-zero `alpha`.
  - GDN effective memory horizon: default `a_proj.bias=0` yields `alpha≈0.50` (~1-token half-life), motivating opt-in `--gdn-long-memory-init` (`[0.50, 0.995]`).
- **DiLoCo Optimal Control (`calc_04`, 10,000-trial MC):** `H=25M` tokens, `outer_lr=0.07`, `norm_eq_gamma=0.65` (`div_prob=0.0`). `GB10 + 2× Kaggle TPU v5e-8` achieves `42,040 tok/s` at `$0.025/hr` (`$1.65` / `10B` tokens).
- **GB10 Roofline (`calc_05`):** Live GB10 runs at `13.84%` MFU (`17.30 TFLOP/s`) due to the 28-expert Python loop + `mask.any()` CUDA-CPU syncs (`--grouped-moe` / `F.grouped_mm` unlocks `3–5×` throughput).

## 2. Prioritized Top-15 Action Matrix

1. **`--grouped-moe` Zero-Sync MoE** (`F.grouped_mm`, `3–5×` GB10 tok/s) — wired into Leg 1F & Stage-2.
2. **`2× Kaggle TPU v5e-8` `$0/1B` DiLoCo** (`H=25M`, `outer_lr=0.07`, `gamma=0.65`).
3. **Stage-2 v3 Data Fix** (3-point content-hash dedup, `system` prompt stripping, 13-gram decon).
4. **Selective MXFP4 / GPTQ-lite** (`19.61 dB` SQNR, no blind Hadamard on Muon weights).
5. **`XTE-MTP` `19.93M` INT4 `DraftCore`** (`2.52–2.62×` decode speedup).
6. **MTP + Aux-CE + Self-KD** (`0.15 / 0.10 / 0.15`).
7. **`TaH2` Pass-1 Lossless Early-Exit** (`tah2_pass1_early_exit`, `p1_thresh=0.95`).
8. **`PAR` Loop-Norm-Anchor** (`--loop-norm-anchor`).
9. **`GDN conv1d` + `GDN-2` Decoupled Gates**.
10. **`Engram-262K` Prelude Hash Memory**.
11. **`Cautious NorMuon` + `NS-10` Cooldown**.
12. **Permissive RLVR (`GSPO + CISPO + DAPO` + `ReTool TIR` + `ThinkPRM`)**.
13. **`xHC` `log_h` & `blocks.1.mix.a_proj` Gradient Audit**.
14. **Blackwell `sm_121` vLLM Serving (`TRITON_ATTN` + `marlin`)**.
15. **Clean-room `Aurelius-Zero-v2`** (`KDA` + Block `AttnRes` + `LatentMoE` + `Clamped SwiGLU`).
