# 18. Aurelius Transfer & ROI Matrix (2026 Research Census Synthesis)

**Date:** 2026-12-24  
**Scope:** Synthesis of 2026 Research Census Divisions `01`–`08`, `11`, `12`, `14`, `15`, `16`, Dec 24 Kaggle empirical pilots (`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`), and codebase audit of [`train_4b_a1b.py`](file:///home/aurelien033/aurelius_zero/train_4b_a1b.py) (`ModelConfig`, `PRESETS`, CLI flags) and [`apply_leg3_master_patch.py`](file:///home/aurelien033/aurelius_zero/apply_leg3_master_patch.py).  
**Hardware Targets:** NVIDIA GB10 (`sm_121`, 128 GB unified LPDDR5X @ 273 GB/s, 99 KiB SMEM/block ceiling, ~1 PFLOPS sparse FP4, ~86.5 TFLOPS BF16 GEMM), Kaggle T4 (16 GB), Colab Paid (L4 24 GB / A100 40–80 GB / TPU v5e-8 & v6e).

---

## 1. Pareto Utility Scoring Rubric

Every candidate upgrade is scored by:
$$U = \frac{P(\text{success}) \cdot E[\text{benefit}] + \text{info\_value}}{\text{normalized\_cost}}$$

- **$P(\text{success}) \in [0, 1]$:** Probability of achieving positive val-loss, throughput, or stability gain without breaking training/serving invariants.
- **$E[\text{benefit}] \in [1, 10]$:** Magnitude of expected impact on loss, MFU/throughput, VRAM, or downstream RLVR/serving capability.
- **$\text{info\_value} \in [0.5, 3.5]$:** Scientific/diagnostic information gained even if the ablation is negative (e.g., falsifying a scaling hypothesis before 11B `v2`).
- **$\text{normalized\_cost} \in [0.5, 3.0]$:** Combined engineering hours, code surface complexity, and GPU/TPU validation cost (`0.5` = turnkey/already written; `1.0` = ~2–4h patch + canary; `2.0+` = multi-day kernel/architecture refactor).

**Phase Classification:**
- **(A)** Stage-2 Leg-3+ (`apply_leg3_master_patch.py` / `train_4b_a1b.py`)
- **(B)** Stage-3A OPD (`train_stage3_opd.py`)
- **(C)** Stage-3B RLVR (`train_stage3_rlvr.py`)
- **(D)** Serving / Speculation (`serve_zero_spec.py`)
- **(E)** Aurelius-Zero-v2 (`11B` / `sm_121`)

---

## 2. Top 30 Actionable Aurelius Upgrades (Ranked by Pareto Utility $U$)

| Rank | Phase | Upgrade & Census Anchor | $P$ | $E[\text{ben}]$ | $\text{Info}$ | $\text{Cost}$ | **$U$** | Existing vs. Net-New Flags / Hooks |
|---:|:---:|:---|---:|---:|---:|---:|---:|:---|
| **1** | **(A)** | **Apply `apply_leg3_master_patch.py` (21 verified fixes)** (`Div 05, 06`) | 0.98 | 9.5 | 1.0 | 0.50 | **20.62** | **Existing:** `--keep-ckpts`, `--muon-sr`, `--polar-express`, `--normuon`, `--cautious`; **Net-new:** Run patcher at Leg-2→Leg-3 boundary |
| **2** | **(A)** | **`LC-mHC` / `pc_cbxhc` Common-Mode Norm Control on `xHCSinkhorn`** (`Div 02, 15`; `arXiv:2612.29156`) | 0.95 | 9.5 | 2.0 | 0.60 | **18.38** | **Existing:** `--pc-cbxhc`, `--xhc-orth-weight`, `--stream-attnres-only`; **Net-new:** `--xhc-lc-mhc` (`g_par P_par + g_perp Q_perp P_perp T`) |
| **3** | **(A)** | **Eliminate Python MoE Loop via `F.grouped_mm` + `SonicMoE` Tile Padding** (`Div 04, 06`; `arXiv:2512.14080`) | 0.92 | 9.0 | 2.0 | 0.80 | **12.85** | **Existing:** `--grouped-moe`; **Net-new:** `--moe-tile-pad 16` (SM121 tile-aligned padding) |
| **4** | **(A)** | **Disable Eager FP8 Fallback & Enforce `<=99 KiB` SMEM `sm_121` Tiles** (`Div 06, 16`) | 0.96 | 8.0 | 1.5 | 0.80 | **11.48** | **Existing:** `--fp8`; **Net-new:** `--fp8-fused-only` (abort/fallback to BF16 if `_can_fp8` lacks fused kernel) |
| **5** | **(C)** | **Anti-Hack Verifier Gate + Static False-Positive Screen** (`Div 11, 14`; `arXiv:2611.10404`, `2612.20932`) | 0.95 | 8.5 | 2.0 | 0.90 | **11.19** | **Existing:** `azr_selfplay_loop.py` `FORBIDDEN_AST_NODES`; **Net-new:** `--rlvr-strip-git`, gold-patch sanity gate, `verify_python_syntax` exec check |
| **6** | **(B/C)** | **Enforce Sequential OPD-then-RL Handoff** (`Div 08`, Kaggle Dec 24; `arXiv:2609.04108`) | 0.95 | 9.0 | 1.5 | 0.90 | **11.17** | **Existing:** `train_stage3_opd.py` → `train_stage3_rlvr.py`; **Net-new:** Disallow joint OPD+RLVR mode; freeze Stage-3A anchor |
| **7** | **(A)** | **`Router Z-Loss` Disable Guard under `moe_dynamic_top_p > 0`** (`Div 04`; `arXiv:2512.13996`) | 0.95 | 6.5 | 1.5 | 0.70 | **10.96** | **Existing:** `--router-z-loss`, `--moe-dynamic-top-p`; **Net-new:** Auto-zero `router_z_loss` when `moe_dynamic_top_p > 0` |
| **8** | **(A)** | **PyTorch 2.10+ `dp_knapsack_sliding_hirschberg` SAC Solver** (`Div 06`; `arXiv:2608.08740`) | 0.92 | 7.5 | 1.5 | 0.80 | **10.50** | **Existing:** `--act-ckpt-policy knapsack`, `--act-ckpt-frac`; **Net-new:** `--sac-hirschberg` (`O(W)` host RAM) |
| **9** | **(A)** | **`SparseLoCo` Persistent Error-Feedback Buffer $e_k$ in `diloco_merge.py`** (`Div 06`, Kaggle Dec 24; `arXiv:2508.15706`) | 0.90 | 8.0 | 2.5 | 1.00 | **9.70** | **Existing:** `diloco_merge.py` `_sparse_compress_delta`; **Net-new:** `--ef-buffer-dir` per-worker residual accumulator |
| **10** | **(A)** | **`Cautious Weight Decay` + `WSM` Final-$K$ Checkpoint Soup** (`Div 05`, Kaggle Dec 24; `arXiv:2510.12402`, `2507.17634`) | 0.92 | 7.0 | 1.5 | 0.85 | **9.34** | **Existing:** `--cautious`, `hyperball_swa`; **Net-new:** `--cautious-wd` (`u * p >= 0` mask), `--wsm-merge-k 5` |
| **11** | **(A)** | **`Exclusive Self-Attention (XSA)` on `1/4` Global GQA Layers** (`Div 02`, Kaggle Dec 24; `arXiv:2603.09078`) | 0.90 | 8.0 | 2.0 | 1.00 | **9.20** | **Existing:** `--attn-diff-gate`, `--qk-l2-clip-threshold`; **Net-new:** `--attn-xsa` (`y - <y, v_hat> v_hat`) |
| **12** | **(A)** | **`Hyperball` LM Head + `Full-Norm` (`QK166`)** (`Div 05`, Kaggle Dec 24; `arXiv:2606.16899`) | 0.88 | 8.5 | 2.0 | 1.10 | **8.62** | **Existing:** `--qk-l2-clip-threshold`, `--rms-vis-scale`; **Net-new:** `--hyperball-head`, `--qk-scale-mult 1.66` |
| **13** | **(A)** | **`Build Shards v8`: `Dolma 3` (`dolmino`/`longmino`), `Nemotron-Math-v2` (`cc-by-4.0`), `OpenCodeReasoning-2` + SA Guard** (`Div 07`) | 0.92 | 8.0 | 1.5 | 1.10 | **8.05** | **Existing:** `build_shards_v7_marin_nemotron.py`, `HELD_OUT_EVAL_REPOS`; **Net-new:** `v8` mix + `commercial_clean` SA filter + 13-gram Putnam/SWE-Verified decontam |
| **14** | **(A)** | **`Partial-RoPE (50%)` + `3:1 NoPE` + `LogScale` on Global Layers** (`Div 02`, Kaggle Dec 24; `arXiv:2603.11611`, `2501.18795`) | 0.88 | 7.5 | 2.0 | 1.10 | **7.82** | **Existing:** `--gqa-log-scaling-alpha`, `--gqa-log-scaling-n-floor`; **Net-new:** `--partial-rope-frac 0.5`, `--global-nope` |
| **15** | **(C)** | **`CEPO` Contrastive Batch Rollout Weighting** (`Div 08`; `arXiv:2605.19436`) | 0.85 | 7.5 | 2.0 | 1.10 | **7.61** | **Existing:** `trust_gated_gspo_cispo_loss` in `train_stage3_rlvr.py`; **Net-new:** `--cepo-weight` (contrast accepted vs rejected batch rollouts) |
| **16** | **(B)** | **`Purified OPSD` PMI Baseline + `BranchOPD` Uncertainty Forking** (`Div 08`; `arXiv:2607.02234`, `2610.13481`) | 0.85 | 8.0 | 2.0 | 1.20 | **7.33** | **Existing:** `compute_opd_gate`, `--opd-reverse`; **Net-new:** `--opsd-pmi-purify`, `--branch-opd-entropy-thresh` |
| **17** | **(C)** | **`Observation Masking` + Hermes `<tool_call>` Multi-Turn RLVR** (`Div 11`; `arXiv:2508.21433`) | 0.90 | 7.5 | 1.5 | 1.20 | **6.88** | **Existing:** `train_stage3_rlvr.py`; **Net-new:** `--obs-mask-turns 3`, Hermes ChatML `<tool_call>` formatter |
| **18** | **(A)** | **`FlexAttention` Bucket-Padding + Out-of-Graph `BlockMask` + `nn.LinearCrossEntropyLoss`** (`Div 06, 16`) | 0.88 | 7.5 | 1.5 | 1.20 | **6.75** | **Existing:** `--doc-mask`, `--liger-ce`; **Net-new:** `--bucket-pad-mult 128`, `--torch-linear-ce` (PyTorch 2.13) |
| **19** | **(D)** | **`FlashLoop` Lazy Core Updates & KV-Residual Quantization** (`Div 03`; `arXiv:2609.29812`) | 0.82 | 8.0 | 2.5 | 1.40 | **6.47** | **Existing:** `forward_stage2_from_memo`, `ZeroStateCache` in `serve_zero_spec.py`; **Net-new:** `--flashloop-sparse-thresh`, `--kv-res-quant` |
| **20** | **(D)** | **`SpecOPD` Indexed GDN State-Replay + `VAT` Verification Head** (`Div 08`; `arXiv:2611.02846`, `2608.30135`) | 0.80 | 8.5 | 2.5 | 1.50 | **6.20** | **Existing:** `BlockDiffusionDrafter`, `bd_speculative_generate`; **Net-new:** `--specopd-tree-pack`, `--vat-verify-head` |
| **21** | **(C)** | **`OPDVR` ReLU-Gated Token Rewards + `AWE` Online Drift Monitor** (`Div 08, 14`; `arXiv:2608.24696`, `2612.20932`) | 0.82 | 7.5 | 2.5 | 1.50 | **5.77** | **Existing:** `train_stage3_rlvr.py`; **Net-new:** `--opdvr-alpha`, `--awe-probe-path` |
| **22** | **(A)** | **`KDA+` Symmetric Square-Root Erase Factorization** (`Div 02, 15`, Kaggle Dec 24; `arXiv:2611.34051`) | 0.85 | 8.5 | 2.0 | 1.70 | **5.43** | **Existing:** `--gdn2-decoupled`, `--kda-channel-decay`; **Net-new:** `--kda-plus-sym-sqrt` ($\mathcal{O}(\sqrt{T})$ bound) |
| **23** | **(E)** | **`SConv3` (3-site `k=4`) + `BiHyperMoE` (`OrthoH16`)** (`Div 02, 04`, Kaggle Dec 24) | 0.82 | 9.0 | 2.5 | 1.90 | **5.20** | **Existing:** `--gdn-conv`, `--canon-a`; **Net-new:** `--sconv3-sites`, `--bihyper-moe`, `--orthoh16` |
| **24** | **(A)** | **`Decoupled DiLoCo` + `CGAD` Staleness-Aware Async Outer Merge** (`Div 06`; `arXiv:2604.21428`) | 0.82 | 7.5 | 2.0 | 1.60 | **5.09** | **Existing:** `diloco_merge.py`, `run_colab_diloco_direct.py`; **Net-new:** `--cgad-tau-cut`, `--quorum-frac` |
| **25** | **(C)** | **Formal Lean 4 RLVR Hook (`kimina-lean-server`) + `Goedel-Prover-V3` Data** (`Div 07, 12`) | 0.78 | 8.5 | 3.0 | 2.00 | **4.82** | **Existing:** `verify_exact_math`, `verify_python_syntax`; **Net-new:** `--verify-lean4-url` + `sorry`/`admit` AST guard |
| **26** | **(E)** | **`Engram / Off-Layer PLE` (`2B–8B` in GB10 128 GB Unified RAM)** (`Div 01, 08`; `arXiv:2601.07372`) | 0.80 | 9.0 | 3.0 | 2.20 | **4.64** | **Existing:** `--engram-slots`, `--engram-dim`; **Net-new:** `--engram-cpu-pin`, multi-layer PLE lookup |
| **27** | **(E)** | **`LatentMoE` + `MHAR` + `mHC-lite` for `Aurelius-Zero-v2` (11B)** (`Div 02, 04, 15`; `arXiv:2601.18089`, `2607.27230`, `2601.05732`) | 0.78 | 9.2 | 3.0 | 2.40 | **4.24** | **Existing:** `aurelius_zero_v2_arch.py` (`FP32BlockAttnRes`); **Net-new:** `LatentMoE` ($\alpha=2..4$), 4-head `MHAR`, `mHC-lite` |
| **28** | **(D)** | **`MELT` Gated Single-KV Sharing across `loop_core`** (`Div 03`; `arXiv:2605.07721`) | 0.72 | 8.5 | 2.5 | 2.30 | **3.75** | **Existing:** `ZeroStateCache` in `serve_zero_spec.py`; **Net-new:** `--melt-shared-kv` + 2-phase chunk-wise distillation |
| **29** | **(E)** | **`NVFP4 + MS-EDEN` (`16x16` RHT) on Routed MoE Experts Only (`sm_121`)** (`Div 05, 06, 16`; `arXiv:2601.22813`) | 0.70 | 9.0 | 3.0 | 2.80 | **3.32** | **Existing:** `gb10_sm121_moe_canary.py`; **Net-new:** `--nvfp4-moe-mseden` (keep GDN/Attn/Head in BF16) |
| **30** | **(E)** | **`CompleteP` + `Muon` Multi-Axis Width-Depth-Duration Transfer (`4B → 11B`)** (`Div 15`; `arXiv:2612.32809`) | 0.75 | 7.5 | 2.5 | 2.50 | **3.25** | **Existing:** `PRESETS` in `train_4b_a1b.py`; **Net-new:** `--completep-depth-alpha` per-module LR scaling |

---

## 3. Detailed Engineering & Risk Matrix (Top 30 Upgrades)

| Rank | FLOPs Delta | Peak VRAM Delta | GB10 / Colab Throughput Impact | Complexity | Scientific Risk | Rollback Path |
|---:|:---|:---|:---|:---|:---|:---|
| **1** | `-1%` (bincount/scatter) | `-0.5 GiB` (no grad clone) | **+8% to +15% tok/s** (compiled SR + TF32 + pinned H2D) | Already written | Very Low (self-tested) | `git checkout train_4b_a1b.py` |
| **2** | `< +0.1%` | Negligible | **Neutral** (<1% overhead) | Low (~40 LOC) | Low (validated `cm_ratio=0.236`) | Set `--xhc-lc-mhc False` |
| **3** | `0%` (eliminates padding waste) | `-0.3 GiB` | **+25% to +60% GB10 MFU** (removes Python loop) | Low-Med (~80 LOC) | Low (exact numerical equivalence) | Fallback to `--grouped-moe False` |
| **4** | `0%` | `0 GiB` | **Fixes 9.3× eager FP8 slowdown** (`9.35→86.5 TFLOPS`) | Low (~25 LOC) | Very Low | Remove `--fp8` |
| **5** | `0%` (CPU/sandbox) | `0 GiB` | **Neutral** (prevents wasted RLVR steps) | Low (~60 LOC) | Very Low | Disable gate flag |
| **6** | `0%` (reorders stages) | `-15%` (single active stage) | **Neutral** (eliminates joint gradient interference) | Low (pipeline config) | Very Low (Dec 24 Kaggle verified) | Revert to single-stage RLVR |
| **7** | `0%` | `0 GiB` | **Neutral** | Trivial (~5 LOC) | Very Low | Restore `--router-z-loss` |
| **8** | `0%` | **-40% to -60% host solver RAM** | **+25% SAC solve speed** | Low (~30 LOC) | Very Low (exact 0/1 knapsack) | `--act-ckpt-policy uniform` |
| **9** | `0%` | `+1.5 GB` CPU RAM per worker | **Neutral** (async CPU buffer) | Low (~50 LOC) | Low (proven in `SparseLoCo`) | Clear `ef_buffer_dir` |
| **10** | `0%` | `0 GiB` (CPU merge) | **Neutral** (WSM is offline) | Low (~35 LOC) | Very Low (Dec 24 Kaggle verified) | Use single last checkpoint |
| **11** | `< +0.2%` | `0 GiB` | **-2% to -3% tok/s** (tiny projection) | Low (~20 LOC) | Very Low (Dec 24 Kaggle verified) | `--attn-xsa False` |
| **12** | `< +0.5%` | `0 GiB` | **+2.3% tok/s** (observed on Kaggle) | Low (~45 LOC) | Low (ablate on canary first) | Disable `--hyperball-head` |
| **13** | `0%` | `0 GiB` | **Neutral** (offline shard build) | Medium (~150 LOC) | Low (improves data quality/license safety) | Point `--shards-dir` to `v7` |
| **14** | **-1.5% attn** | `-5%` RoPE cache | **+7.2% tok/s** (observed on Kaggle) | Low (~30 LOC) | Low (preserve 25%+ RoPE on SWA) | `--partial-rope-frac 1.0` |
| **15** | `< +0.5%` | `0 GiB` | **Neutral** (uses existing batch rollouts) | Low (~40 LOC) | Low | Set `--cepo-weight 0.0` |
| **16** | `+5%` (ref-only fwd) | `+0.2 GiB` | **-4% train tok/s** | Medium (~90 LOC) | Low-Med (prevents CoT collapse) | `--opsd-pmi-purify False` |
| **17** | **-40% to -50% tokens** | **-35% KV cache** | **+50% to +80% rollout tok/s** | Medium (~120 LOC) | Low (validated on SWE-bench) | `--obs-mask-turns 0` |
| **18** | `-2%` (no recompile) | **-50% to -75% logits VRAM** | **+10% to +20% T4/L4 tok/s** | Medium (~80 LOC) | Low | `--liger-ce` / eager CE |
| **19** | **-30% core FLOPs** | **-80% loop KV VRAM** | **+1.64× decode tok/s** ($K \ge 3$) | Medium (~150 LOC) | Medium (sparse threshold tuning) | Disable `--flashloop-sparse-thresh` |
| **20** | `+10%` drafter train | `+0.5 GiB` | **+30% to +41% spec acceptance** | Medium (~180 LOC) | Medium | Fallback to `bd_speculative_generate` |
| **21** | `< +1%` | `+0.1 GiB` | **Neutral** | Medium (~100 LOC) | Medium (probe calibration) | `--opdvr-alpha 0.0` |
| **22** | `+2%` | `0 GiB` | **-1% tok/s** (Kaggle: `29.3k` vs `29.5k`) | Medium (~70 LOC) | Low (mathematically bounded) | Revert to `--gdn2-decoupled` |
| **23** | `+3%` | `+0.3 GiB` | **+51% MoE tok/s** (`bihyper_lcmhc`) | Medium (~200 LOC) | Medium (architecture change for `v2`) | Keep Stage-2 `train_4b_a1b.py` |
| **24** | `0%` | `0 GiB` | **~88% async goodput** across WAN | Medium (~140 LOC) | Low-Med | Synchronous `diloco_merge.py` |
| **25** | `0%` GPU (CPU Lean) | `0 GiB` GPU | **Async CPU Lean server** | Med-High (~200 LOC) | Medium (Lean4 Mathlib version pin) | Disable `--verify-lean4-url` |
| **26** | **0% FLOPs** | `+4–16 GB` unified RAM | **-3% to -5% tok/s** (gather latency) | Med-High (~180 LOC) | Medium (cache locality on 273 GB/s) | `--engram-slots 0` |
| **27** | **-20% to -40% MoE** | **-30% MoE weight reads** | **+25% to +45% GB10 tok/s** | High (~350 LOC) | Medium-High (`v2` clean-room) | Keep `zero-4b-a1b-loop2` |
| **28** | `+5%` distill | **-66% to -80% loop KV** | **+15% batch size at $K \ge 4$** | High (~250 LOC) | Medium-High (2-phase distill) | Per-pass `(bi, p_idx)` KV |
| **29** | **-50% tensor-core time** | **-55% MoE weight VRAM** | **+1.8× to +2.5× GB10 prefill/decode** | High (~300 LOC) | High (`E2M1` sensitivity at `1B` active) | Keep BF16/FP8 MoE weights |
| **30** | `0%` | `0 GiB` | **Saves 1–2 full LR sweep runs** | High (math + sweep) | Medium | Empirical LR canary sweep |

---

## 4. Empirical Anchoring Table (Dec 24 Kaggle Pilots)

All metrics directly observed in [`KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md`](file:///home/aurelien033/Aurelius/docs/research_2026_census/KAGGLE_DEC24_MARIN_MOCHI_RESULTS.md):

| Pilot Job (`peak_mem_gb`) | Arm | Dataset | `val_L256` | `val_L512` | `val_L2048` | `tok_per_s` | Transfer Decision |
|---|---|---|---:|---:|---:|---:|:---|
| `mochi_sconv3_latent_moe` (`2.482`) | `base_moe` | `train_0013` | 5.30434 | 5.09805 | — | 20,328.4 | Baseline |
| | `mochi_sconv3_k4` | `train_0013` | **5.21909** | **5.01449** | — | 19,320.7 | **ADOPT (v2/Rank #23):** `-0.084` nats at `L512` |
| | `mochi_latent_quantile_moe` | `train_0013` | 5.39366 | 5.21121 | — | 21,043.8 | **REJECT:** `+0.113` nats regression |
| | `mochi_sconv3_latent_bihyper_lcmhc` | `train_0013` | 5.25484 | 5.10175 | — | **27,834.2** | **CONDITIONAL:** `+36.9%` tok/s |
| `mochi_hybrid_nope_partialrope` (`1.058`) | `rope_base` | `train_0013` | 5.15657 | 4.91355 | 4.90746 | 63,162.4 | Baseline |
| | `mochi_3to1_nope_logscale` | `train_0013` | 5.13664 | 4.93136 | 4.88153 | **67,699.4** | **ADOPT (Rank #14):** beats `L2048` at `+7.2%` tok/s |
| | `mochi_full_attn_xsa_qk166` | `train_0013` | **5.08081** | **4.89470** | **4.87208** | 61,090.9 | **ADOPT (Rank #11):** best loss across all lengths |
| `mochi_emb_rmsnorm_hyperball_head` (`1.543`) | `base_gqa` | `train_0025` | 4.18127 | 3.84176 | — | 81,188.3 | Baseline |
| | `emb_rmsnorm` | `train_0025` | 4.17848 | 3.83994 | — | **97,803.9** | **CONDITIONAL:** `+20.5%` tok/s |
| | `mochi_full_norm_qk166` | `train_0025` | **3.99157** | **3.71536** | — | 83,041.0 | **ADOPT (Rank #12):** `-0.126` nats at `L512` |
| `winner_bihyper_lcmhc_orthoh16` (`2.649`) | `base_gdn_moe` | `train_0025` | 4.50300 | 3.91399 | — | 11,544.3 | Baseline |
| | `bihyper_lcmhc` | `train_0025` | 4.46536 | 3.90673 | — | **19,918.1** | **ADOPT (Rank #2/#23):** `+72.5%` tok/s + better loss |
| | `orthoh16_gdn` | `train_0025` | **4.27718** | **3.69302** | — | 11,972.1 | **ADOPT (Rank #23):** `-0.221` nats at `L512` |
| `winner_phantom_k2_xsa_mochi` (`1.442`) | `full_k2` | `train_0013` | **5.21071** | **4.99841** | — | 57,686.5 | **KEEP FULL K=2** |
| | `phantom_k2` | `train_0013` | 5.39088 | 5.16732 | — | **78,978.9** | **REJECT:** `+0.169` nats regression at `L512` |
| `winner_diloco_h400_hyperball_swa` (`1.274`) | `single_branch` | `train_0013` | 4.94028 | — | — | — | Baseline |
| | `mochi_hyperball_swa` | `train_0013` | **4.86566** | — | — | — | **ADOPT (Rank #10):** `-0.075` nats vs single branch |
| | `diloco_h400_snr_sparseloco20` | `train_0013` | 5.83206 | — | — | — | **FIX FIRST (Rank #9):** needs local EF buffer $e_k$ (`cos=0.9197`) |
| `mamba3_trapezoidal_mimo_gdn` (`1.572`) | `chunk_gdn` | `train_0025` | 4.28708 | 3.73226 | — | 29,510.9 | Baseline |
| | `gdn_trapezoidal` | `train_0025` | 4.50111 | 3.84416 | — | 30,053.5 | **REJECT:** `+0.112` nats regression |
| | `gdn_mamba3_kda_plus` | `train_0025` | **4.23989** | **3.63175** | — | 29,285.3 | **ADOPT (Rank #22):** `-0.101` nats at `L512` |
| `opd_branch_drgrpo_gspo_chain` (`1.030`) | `sft_base` | `train_0025` | 4.96434 | — | — | — | Baseline |
| | `joint_opd_rl` | `train_0025` | 6.99225 | — | — | — | **REJECT (Rank #6):** `+2.028` nats collapse |
| | `seq_opd_then_drgrpo` | `train_0025` | **4.94587** | — | — | — | **ADOPT (Rank #6):** best sequential chain |

---

## 5. Concrete Compute-Budget Execution Plans (`$0` to `$1,000`)

Hardware baselines:
- **GB10 (`sm_121`, owned, `$0` marginal cloud cost):** 128 GB unified LPDDR5X (`273 GB/s`), `GB10_GPU_FRAC=0.85`, `GB10_MEMMAX=95G`. Ideal for Stage-2 continuous runs, Stage-3A/3B, and `serve_zero_spec.py`.
- **Kaggle T4 (`$0`, 30h/wk):** 16 GB VRAM. Ideal for fast canary ablations (`1–3 GB` peak) and `SConv3`/`XSA`/`KDA+` micro-pilots.
- **Colab Paid (`L4` 24 GB ~$0.50/hr, `A100` 40–80 GB ~$1.50–$2.50/hr, `TPU v5e-8` / `v6e`):** High-bandwidth DiLoCo burst nodes (`run_colab_diloco_direct.py` + `diloco_merge.py`).

### Tier 1: `$0` Budget (GB10 Owned + Kaggle T4 Free)
- **Execute Ranks #1–#8, #10–#12:** Apply [`apply_leg3_master_patch.py`](file:///home/aurelien033/aurelius_zero/apply_leg3_master_patch.py), add `LC-mHC` (`#2`), `F.grouped_mm` tile padding (`#3`), `Z-loss` guard (`#7`), and `Hirschberg` SAC (`#8`) on GB10 for Stage-2 Leg-3+.
- **Kaggle T4 Canaries:** Run `XSA` (`#11`), `Hyperball Head + QK166` (`#12`), and `Cautious WD + WSM` (`#10`) 500-step ablations at `seq_len=512..2048` (`<3 GB` VRAM).
- **Stage-3 Prep:** Implement Anti-Hack Verifier Gate (`#5`) and Sequential OPD-then-RL (`#6`) on GB10 (`CUDA_VISIBLE_DEVICES=""` CPU unit tests first).

### Tier 2: `$25` Budget (Colab Pro + ~10h L4/A100)
- **All `$0` deliverables**, plus:
- **DiLoCo Error-Feedback Canary (`#9`):** Test `SparseLoCo` local error-feedback buffer $e_k$ on 2× Colab L4 (`H=400`) to close the `5.832 → 4.865` `val_L256` gap observed on Dec 24.
- **Data Hygiene (`#13`):** Run `build_shards_v7_marin_nemotron.py` → `v8` shard build + 13-gram decontamination on CPU/T4.

### Tier 3: `$50` Budget (~25h Colab A100-40GB / L4)
- **All `$25` deliverables**, plus:
- **Stage-2 Leg-3+ Burst:** 2× A100 DiLoCo burst (`H=400`) with `LC-mHC` + `F.grouped_mm` + `XSA` + `Partial-RoPE/NoPE` (`#14`), merging into GB10 via `WSM` (`#10`).
- **Stage-3A OPD Pilot (`#16`):** Run `Purified OPSD` + `BranchOPD` on GB10 with `PassAwareLoRALinear` (`train_stage3_opd.py`).

### Tier 4: `$100` Budget (~50h Colab A100 / TPU v5e-8)
- **All `$50` deliverables**, plus:
- **TPU v5e-8 Burst (`train_4b_a1b_tpu_jax.py`):** 500M–1B token mid-training anneal on `v8` shards (`Dolmino` + `Nemotron-Math-v2` `cc-by-4.0` + `OpenCodeReasoning-2`).
- **Stage-3B RLVR (`#15`, `#17`, `#21`):** Run `CEPO` + `Observation Masking` + `OPDVR`/`AWE` on GB10 (`train_stage3_rlvr.py`).

### Tier 5: `$250` Budget (~100h A100-80GB / TPU v5e-8)
- **All `$100` deliverables**, plus:
- **Full `KDA+` + `Longmino` 32K Context Extension (`#22`, `#18`):** Extend `zero-4b-a1b-loop2` from `2K → 8K → 32K` using `FlexAttention` bucket-padding and `KDA+` symmetric sqrt erase.
- **Serving Optimization (`#19`, `#20`):** Implement `FlashLoop` + `SpecOPD`/`VAT` on `serve_zero_spec.py` and benchmark GB10 decode tok/s.

### Tier 6: `$500` Budget (~200h A100-80GB / TPU v6e)
- **All `$250` deliverables**, plus:
- **Formal Lean 4 RLVR (`#25`):** Deploy `kimina-lean-server` + `Goedel-Prover-V3` trajectories in `train_stage3_rlvr.py` across 2,000+ RLVR steps on A100-80GB + GB10.
- **`Aurelius-Zero-v2` (`11B`) Architecture Canary (`#23`, `#26`, `#27`, `#30`):** Train a `1.5B-A0.4B` proxy of `v2` (`SConv3` + `BiHyperMoE` + `LatentMoE` + `MHAR` + `mHC-lite` + `CompleteP`) to validate scaling exponents before `11B` commitment.

### Tier 7: `$1,000` Budget (~400h A100-80GB / TPU v6e)
- **All `$500` deliverables**, plus:
- **`Aurelius-Zero-v2` (`11B`) Stage-1 Pretrain Launch:** Launch `11B` (`~2.2B` active) with `Engram/PLE` (`#26`, pinned in GB10 128 GB RAM), `LatentMoE` (`#27`), `SConv3` (`#23`), and `CompleteP` (`#30`) on TPU v6e / A100-80GB cluster using `Decoupled DiLoCo + CGAD` (`#24`).
- **Blackwell `NVFP4 + MS-EDEN` Kernel Qualification (`#29`):** Qualify `sm_121` NVFP4 MoE-only quantization on GB10 against BF16 `LiveCodeBench` and `MATH-500` baselines.
